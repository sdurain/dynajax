"""`Structure`: a meshed solid with its supports, loads and contacts, assembled as a function of named values.

A structure is built from the declarations of a `model.Setup` (``setup.build()``), once: the checks, the blocks of
cells, the dof numbering, the sparse pattern, the contact pairs and the geometry of the cells. Then, with the named
values ``"<declaration>.<keyword>"`` of the setup (``structure.values``):

    structure = setup.build()
    K, M, f = structure.stiffness(), structure.mass(), structure.load()   # on the free dofs: K u_f = f
    M = structure.mass(lumped=True)                      # diagonal, on the pattern of K
    K = structure.stiffness({"polymer.E": 2500.0})       # values: optional and partial, the others declared
    W = structure.strain_energy(u)                       # u [n_nodes, d], the prescribed dofs included
    state = structure.stress_state(u)                    # StressState: stress, strain [n_nodes, 3, 3]
    state = structure.contact_state(u)                   # ContactState: gap, pressure, force, energy,
                                                         # traction, slip, status, normal, tangential

**The named values** (``structure.values``, a flat dict of arrays, its keys never split) are the leaves of the
structure: a new value never compiles again, ``jax.vmap``, ``jax.grad`` and the DOE take them directly. Wherever
values are given, they are optional and partial, and a key unknown fails with the close names (`model._values`). What
stays static: the regions, the prescribed components, the formulations, the laws, the contact pairs, ``total=`` and
the shapes of the values (a field given where a number was declared compiles once more). The shape of the solid
changes by `with_nodes`.

**The blocks** are the cells of one elements declaration (``Setup.elements``), one law and one type: the declarations
in their order, then the solid cells that none covers (solids, the default); in each, the laws in the order of their
materials, then the types in the order of the mesh. Each block has its formulation, its law (and the parameters of
its law, `elements.materials`: ``E`` and ``nu``, or the nine of an orthotropic material) and its integration, so
that the formulations of the declarations and the laws of the materials may differ. In a plane
model the integration weights of the cells are areas (``geometry``) and the thickness, a value of the elements
declaration, multiplies them at each use (stiffness, mass, energy, contact, pressure, gravity); in axisymmetry they
carry 2 pi r (the whole revolution).

**The two rules of a block in reduced integration** (``integration="reduced"``: the hex20 at 2x2x2, the quad8 at 2x2):
the reduced rule (``geometry``, ``topology.references``) serves the stiffness, the strain energy, the internal forces,
the lifting of the imposed displacements, the hoop terms and the stresses; the full rule (``full_dV``,
``topology.full_references``) serves the mass, the nodal volumes of the gravity and `cell_volume`, which are then
those of full integration, bit for bit (a consistent mass at 2x2x2 would be singular). A block in full integration
has one rule (``full_dV`` None), and computes as without this option. The build says at WARNING level the reduced
cells that have another cell across a facet in fewer than two of their directions (none of them in 2D): a cell alone,
a row or a column one cell across, whose reduced rule leaves spurious zero-energy modes.

**The mean dilatation** (``integration="bbar"``, the hex8): one rule, the full one, and the dilatation of each point
replaced by its mean over the cell (`elements.solid`, the B-bar method) in the stiffness, the strain energy, the
internal forces, the lifting and the stresses; the mean of the gradients is computed from ``geometry`` at each use
(`_means`), so that it follows `with_nodes` and adds no leaf. The mass, the gravity and `cell_volume` are those of
full integration, bit for bit (the same blocks).

**The axes of the materials** (``Setup.assign(material, cells, frame=)``, task T03.4, decision
``docs/decisions/2026-12-15-material-frames.md``): the cells of an assignment with a frame (``Setup.frame``) take its
axes, R [3, 3] per cell or per point (``_frames``: its columns x_m, y_m, z_m in the global axes), and every kernel of
the law (``elements.solid``, ``frame=``) reads it on R^T eps R: the stiffness, the energy and its forces, the cell
matrices, the stresses. Rectangular: the same R for the cells of the assignment, from the named value ``"<frame>.axes"``
(Gram-Schmidt of its first two rows); cylindrical: R at each point of the rule of the stiffness (radial, tangential,
axial), the points a leaf of the geometry (``frame_points``) that `with_nodes` recomputes, from the named values
``"<frame>.origin"`` and ``"<frame>.axis"``; in axisymmetry, the permutation (r, hoop, axis). The blocks stay those of
one declaration, one law and one type: the cells of a block may have several frames (``topology.cell_frames``), those
without one the identity, exact.

**The mass** (`mass`): consistent, or lumped (diagonal): the row sums of the consistent mass of the linear cells
(hex8, tet4, quad4, tri3), its diagonal scaled to the mass of the cell for the quadratic ones (hex20, tet10, quad8,
tri6; Hinton, Rock and Zienkiewicz); every cell the same mass in both, the thickness in plane, 2 pi r in axisymmetry.
A transient analysis takes from the structure, beside K, M and the loads: the inertia on every dof without a matrix
(``_inertia``: the coupling of the accelerations of the prescribed dofs), Rayleigh's damping of ``Setup.damping`` and
the initial velocities of ``Setup.initial_velocity`` (``_velocity``); on a path of instants, the values that enter K,
M or C and the initial velocities are refused (``_path(..., analysis="transient")``).

**The damping** is C = sum over the cells of (alpha_c M_c + beta_c K_c), alpha_c and beta_c the sums of those of the
damping of the structure (`Setup.damping`, every cell) and of the material of each cell (``Setup.material(...,
damping_mass=, damping_stiffness=)``; 0 on a cell of none), M_c the consistent or lumped mass of the cell: assembled on
the pattern of K (``_damping``), or its force C v on every dof without a matrix (``_damping_force``: the inertia and the
internal forces of the cells weighed by their alpha_c and beta_c); ``_rayleigh`` gives the alpha and the beta of each
combination (the stable step of central differences takes the largest damping ratio among them). One damping that takes
every cell is C = alpha M + beta K, computed as such. **The modal damping ratio** zeta of the damping of the structure
(``Setup.damping(..., ratio=)``, task T02.7) is no matrix of cells: ``_modal_ratio`` gives it to the analyses that take
the modes (the transient of ``transient_settings(modes=n)``: C_r = Phi^T C Phi + diag(2 zeta omega)), ``_unmodal``
refuses it (not zero) where the modes are not taken; ``_damping`` and ``_damping_force`` leave it out.

**The discrete cells** (springs and point masses, `elements.discrete`; ``Setup.elements(..., formulation="spring" |
"point_mass")``) have no reference element, so they are blocks apart (``topology.discrete``, one per declaration and
cell type), after the continuous ones in every list that goes to the `Assembler` (`_element_stiffness`,
`_element_mass`: a spring has a zero mass matrix there, a point mass a zero stiffness, one pattern for K and M). The
continuous lists (``geometry``, ``topology.references``, ``connectivities``...) hold the continuous blocks alone. A
spring gives the energy 1/2 u_e^T K_e u_e, so that K is still the Hessian of `strain_energy`; the coordinates of its
nodes are a leaf (``discrete_nodes``, followed by `with_nodes`), from which the direction of an ``axial`` spring is
computed. `cell_volume` is zero on them, and their cells have no material.

**The trusses and beams** (``Setup.elements(..., formulation="truss" | "beam")`` on ``bar2`` and ``beam2`` cells,
`elements.beam`, task T04.6) are discrete blocks too, one per declaration, material and cell type
(``_Discrete.material``: their cells have a material, isotropic, which gives E, nu and rho): their element matrices
in the global axes come from the coordinates of their nodes (``discrete_nodes``), the values of their material and of
their declaration (the section, and the orientation of a beam, from which its frame is computed at each use:
``jax.vmap`` over the orientation recomputes it); their energy is 1/2 u_e^T K_e u_e, their consistent mass that of
`elements.beam`, their lumped one the diagonal of `elements.beam.truss_mass` and `elements.beam.lumped_mass`, their
gravity rho A L g / 2 on each node. A truss carries the translations of its nodes, a beam their six dofs (its nodes
have the rotations). `cell_volume` is zero on them too.

**The shells** (``Setup.elements(..., formulation="shell")`` on the planar cells of a 3D model, flat ``quad4`` and
``tri3``, curved ``quad8`` and ``tri6``: `elements.shell`, tasks T04.4 and T04.5) are discrete blocks as the beams, one
per declaration, material and cell type, the first ones of ``topology.discrete``: their matrices in the global axes come
from the coordinates of their nodes, E, nu and rho of their material, and the named values ``thickness`` and
``drilling`` of their declaration; six dofs per node, the energy 1/2 u_e^T K_e u_e, the consistent and the lumped mass
with the inertia of the rotations, the gravity rho t g int N_a dA. `cell_volume` is t times their area. A node that a
solid shares gives it its translations only: a hinge.

**The cell matrices** (`_cell_matrices`, `_internal_force`): the blocks of a linear law in small strain
(``topology.linear``: the law in `elements.materials._LINEAR`, isotropic or orthotropic elasticity) have a strain
energy exactly 1/2 u_e^T K_e u_e per cell, K_e their element stiffness (the Hessian of that energy, with the same
geometry, kinematics and law: the full, reduced or mean-dilatation rule, the hoop strain, the thickness, plane
stress). A transient analysis computes K_e once (outside its time loop) and takes its internal forces as K_e u_e
scattered on the nodes, instead of the gradient of the energy at the quadrature points (the force alone 7 times faster
on the GPU from 55 000 to 418 000 dofs, 5 times on the CPU from 1200 to 55 000, a hex8 beam: decision
``docs/decisions/2026-11-29-cell-matrices.md``), and assembles K, C and the bound of the stable step from the same K_e
(a static analysis assembles K from it, and keeps the gradient of the energy for its few internal forces). The cell
matrices of a case are kept within `_CELL_MATRIX_BYTES` (all the blocks together, by the static shapes); beyond, every
block takes the gradient of its energy (said at INFO level). The other laws keep the gradient of their energy. Nothing
public changes; the results are those of the energy to the round-off (1e-16 to 4e-16 of the largest force per
evaluation, measured).

**The cell matrices of a batch over E** (task P12, decision ``docs/decisions/2026-11-30-shared-cell-matrices.md``):
the energy of the isotropic law is proportional to E (`elements.materials._SCALES`), so that K_e(E, nu) = E K_e(1, nu)
under every hypothesis. An analysis in time keeps, for its blocks, K_e(1, nu) and E of each cell apart (`_Scaled`,
`_element_stiffness` with ``scaled``): its forces are E_c (K_e(1) u_e), E applied after the product at each step, K
and C assembled from E_c K_e(1), Irons' bound (E_c / rho_c) lambda(K_e(1), M_e(1)). K_e(1) does not depend on E nor on
rho: under ``jax.vmap`` over them (the usual design of experiments), JAX does not batch it, and every step of the batch
reads one K_e(1) instead of one K_e per case (and the eigenvalues of the cells are computed once). Over nu, a thickness
or the coordinates, JAX batches it, one per case, as before; give in the batch only the values that vary (a nu given
per case, even constant, is batched). The orthotropic law keeps its K_e whole (its ratios of moduli enter it). The
public operators (`stiffness`, `mass`) and the statics keep the K_e of the law, bit for bit.

**The loads** (`load`): the forces on nodes, the pressures on facets (-p t int N_a n dS, `elements.surface`) and the
gravities of cells (rho t g int N_a dV, `elements.solid.nodal_volumes`). The integrals are geometric, computed with the
geometry of the cells (``load_geometry``, followed by `with_nodes`); p, g, rho and t are values read at each use.

**The spins** (``Setup.spin``, task T06.1, decision ``docs/decisions/2026-12-15-spin.md``; ``topology.spins`` and
``topology.spin_cells``, per continuous block the index of the spin of each cell, -1 for none): the model of their
cells is that of their rotating frame, speed Omega about the unit axis e through the point P, M a + (C + G) v + (K -
K_s) u = f + f_c, the three terms from the scalar consistent mass m_ab = int rho N_a N_b dV of each cell (the full
rule, whatever the mass of the analysis): the softening K_s = Omega^2 m (x) Pi (Pi = I - e e^T) in `_element_stiffness`
(``_softened``) and its potential -Omega^2 / 2 int rho |Pi u|^2 in `_energy` (``_spin_energy``), the centrifugal load
f_c,a = Omega^2 Pi sum_b m_ab (X_b - P) in `_external` (``_centrifugal``), the gyroscopic matrix G = 2 Omega m (x) [e x]
(`gyroscopic`, and its force without a matrix ``_gyroscopic_force``, `analysis._transient_system`). In plane, e = z:
Pi = I; in axisymmetry Pi = diag(1, 0) and G = 0. The blocks that spin take the gradient of their energy (no cell
matrices, no `_Scaled`): the translation trick of the cell matrices does not hold for K_s. The beta K of Rayleigh's
damping takes the elastic K, without K_s (``spun=False``: the softening comes of the inertia, not of the matter).
Without a spin, nothing changes, bit for bit.

**The dofs**: the dofs of the displacements (``Setup.displacement``) are prescribed, their values entering by lifting:
`load` holds the term -K_fp u_p of the imposed displacements, so that K u_f = f. A dof that two displacements
prescribe takes the value of the first one (each derivative goes to one name). The nodes of no cell are dropped:
their dofs are no unknowns, their displacements and reactions zero, and a force leaves them out (a total force is
split over the nodes of its region that are in cells).

**The linear relations** (``Setup.constraint``, the supports driven by a force of ``Setup.displacement``, the bonds of
``Setup.bond``, `model._bond`; decision ``docs/decisions/2026-12-03-linear-constraints.md``) are eliminated master-slave
in the dof numbering (`assembly.dofs`): u = T q + u_0, the slaves out of the free dofs. `stiffness`, `mass` and `load`
are T^T K T, T^T M T and T^T (f - K u_0) on the retained dofs (the lumped mass T^T M_L T: diagonal when no slave has two
masters, else on the pattern of K); the lifting u_0 holds on the slaves B_S u_P + V_S v (the prescribed dofs of their
equations and the values ``"<name>.value"``); the reactions of the prescribed dofs hold the forces that the relations
bring them, r_P + B_S^T r_S. A node that a relation names keeps its dofs along the components it names, in no cell too.

`Structure` is a JAX pytree: pass it as an argument of jitted functions (``jax.vmap(static_analysis, in_axes=(None,
0))``), so that its arrays are arguments and not constants baked into the compiled program. The geometry of every
cell (shape-function gradients, integration weights) is computed once and kept; `with_nodes` recomputes it for new
coordinates, differentiably (shape derivatives). The build writes its counts at INFO level to the logger
``dyna_jax.model.structure``, one line (``"structure: 119 186 nodes, 97 872 cells (97 872 hex8); 4 materials; 337 074
free dofs of 357 558; 1 contact, 441 pairs; 12 s"``) and one per contact (its pairs, penalty, friction, gap, drive;
its details on the lines after it), and the rest at DEBUG level (blocks, prescribed dofs, nonzeros, loads, named
values; task MD7).
"""
from __future__ import annotations

import functools
import logging
import operator
import time
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import cg
from jax.tree_util import register_pytree_node_class

import scipy.sparse as sp

from dyna_jax import _messages as _say
from dyna_jax.assembly.assembler import Assembler
from dyna_jax.assembly.dofs import DofMap, _SingularRelations
from dyna_jax.elements import beam, discrete, materials, reference_element, shell, solid, surface
from dyna_jax.linalg.sparse import SparseMatrix
from dyna_jax.model import _bond, _connections, _frames, _regions, _values
from dyna_jax.model import contact as _contact
from dyna_jax.model.contact import ContactState
from dyna_jax.model.mesh import _CORNERS, _EDGES, _LINEAR, Mesh, _facet_blocks, _shared_directions
from dyna_jax.model import stress as _stress
from dyna_jax.model.stress import StressState

if TYPE_CHECKING:
    from dyna_jax.model.product import ProductTree


#: The components of a displacement and of a force, by dof of a node: the translations, then the rotations (6 dofs per
#: node in a model with rotations, task T04.3).
_COMPONENTS = ("x", "y", "z", "rx", "ry", "rz")
#: The declarations of loads (``Setup.force``, ``pressure``, ``gravity``, the imposed displacements and the forces of
#: ``displacement``, the second members of ``constraint``): linear in their amplitudes, each with an optional phase (a
#: harmonic analysis; a constraint has none: in phase).
_LOADS = ("force", "pressure", "gravity", "displacement", "constraint")
#: The relative residual of the conjugate gradients of `Structure._free`, their most iterations (2 to 77 measured), the
#: residual above which they failed, and its message.
_SETTLED, _SETTLING, _UNSETTLED = 1e-14, 10_000, 1e-10
_NOT_SETTLED = ("the start of a transient analysis: the displacement or the velocity given could not be projected on "
                "the motions that the relations of the model (supports in a frame, bonds, connections, constraints) "
                "admit: the conjugate gradients did not converge. A value given is not finite, or two relations are "
                "nearly the same: remove one of them")
#: The keyword of the phase of a load declaration (radians): ``"<load>.phase"``.
_PHASE = "phase"
#: The analyses of `Structure._path` and the step of their paths.
_ANALYSES = {"static": "increment", "transient": "instant", "harmonic": "frequency"}
#: The forms of the laws under plane stress, built once per law (`_density`).
_CONDENSED: dict = {}
#: The reference elements of the builds, one per (cell type, order) (`_reference`): static data of the compiled
#: programs (compared by identity), shared by every structure so that a new build compiles nothing again.
_REFERENCES: dict = {}
#: The cell types of a reduced rule (``Setup.elements(..., integration="reduced")``) and its Gauss points per
#: direction.
_REDUCED = {"hex20": 2, "quad8": 2}
#: The budget of the cell matrices of a case (`Structure._cell_matrices`), in bytes: 8 n_cells (d n)^2 summed over
#: the linear blocks (hex8 4608 bytes a cell, hex20 28 800, tet4 1152, tet10 7200, quad4 512, quad8 2048, tri3 288,
#: tri6 1152; a shell quad4 4608, tri3 2592, quad8 18 432, tri6 10 368). 1 GiB holds the hex8 beam of 418 176
#: free dofs (131 072 cells, 604 MB);
#: beyond, every block takes the gradient of its energy. Per case: under ``jax.vmap`` over values that enter K each case
#: has its own K_e (B times the memory; a traced function does not see the size of its batch), and the reverse mode
#: keeps a cotangent of the same size; but over E and rho alone a block of the isotropic law keeps one K_e(1) for the
#: batch and E per case (`_Scaled`, task P12: the memory of one case, and no cotangent of K_e when nu is not
#: differentiated). It counts what the cell matrices add: the element stiffness [n_cells, d n, d n] of every block, from
#: which they are transposed, is computed for K without them too, so that before the time loop the two may live together
#: (measured, the temporaries of central differences on the hex8 beam of 55 488 dofs, 75 MB of K_e: 180 MB with the cell
#: matrices against 195 MB without).
_CELL_MATRIX_BYTES = 2 ** 30
#: The curvatures b^2 kappa / t, the twist along the strip and the curvature of its section, from which a strip one cell
#: of width b across is said wrong (`_check_strips`): in quad8 the rotation of a blade under a couple is then 0.86 to
#: 0.92 of that of a fine mesh, the frequencies of a gutter within 5 % (0.78 to 0.94 from 60); in tri6, a third to 0.8.
_STRIPS = {"quad8": (8.0, 20.0), "tri6": (1.0, 1.0)}
#: The formulations of the discrete blocks that turn their nodes whatever their keywords (six dofs per node).
_TURNING = ("beam", "shell")
#: The warping of a quad4 shell (`elements.shell.warping`) beyond which the build says it at WARNING level: its cells
#: are flat, the curvature of the warping within them neglected (the twisted beam of MacNeal and Harder in 2 x 2 cells,
#: warped by 0.06: 5 and 16 % from the reference, against 0.1 and 2 % in 24 x 4, by 0.012; decision
#: 2026-12-13-linear-shells).
_WARPED = 0.05

_log = logging.getLogger(__name__)

#: The name of the damping of the whole structure (`Setup.damping`, no name).
_GLOBAL = "damping"
#: The keywords of the Rayleigh damping of a material (``Setup.material(..., damping_mass=, damping_stiffness=)``):
#: its named values ``"<material>.damping_mass"`` and ``"<material>.damping_stiffness"``, numbers (task MD8).
_DAMPED = ("damping_mass", "damping_stiffness")


def _plus(a, b):
    """a + b, concrete when both are (a ``jnp`` sum under ``jax.jit`` is traced even of two constants: the tests of
    `analysis._explicit._undamped` tell a known value from a traced one)."""
    if isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer):
        return a + b
    return jnp.asarray(np.asarray(a) + np.asarray(b))


@register_pytree_node_class
class _Scaled:
    """The element stiffness of the cells of a block whose law has a scale (`elements.materials._SCALES`: E of the
    isotropic law), as K_e = scale_c matrix_c: ``matrix`` the K_e of the cells at the unit scale (E = 1, the other
    parameters theirs), [n_cells, d n, d n] (`Structure._element_stiffness` with ``scaled``) or, with ``last``, the
    cells last [d n, d n, n_cells] (`Structure._cell_matrices`), ``scale`` [n_cells] the scale of each cell (its E).
    ``matrix`` is computed without the scale (1 in its place, never a value drawn from it): under ``jax.vmap`` over the
    scale (and rho) it is not batched, one for the batch, and each case multiplies the products K_e u_e by its scale,
    after them (`Structure._internal_force`). A pytree of two leaves, ``last`` static (the layout is never guessed
    from the shapes: a block of 24 hex8 cells has n_cells = d n); ``matrix, scale = entry`` unpacks it (task P12)."""

    def __init__(self, matrix, scale, last: bool = False):
        self.matrix, self.scale, self.last = matrix, scale, last

    def __iter__(self):
        return iter((self.matrix, self.scale))

    def tree_flatten(self):
        return (self.matrix, self.scale), self.last

    @classmethod
    def tree_unflatten(cls, last, children):
        return cls(*children, last)


def _whole(stiffness):
    """The K_e [n_cells, d n, d n] of an entry of `Structure._element_stiffness`: ``scale_c matrix_c`` of a `_Scaled`
    (the assembly of K and C of an analysis: one K_e per case under ``jax.vmap`` over the scale, as before), the
    entry itself otherwise (an array, or None). The cells-last entries of `Structure._cell_matrices` are refused."""
    if isinstance(stiffness, _Scaled):
        if stiffness.last:
            raise ValueError("_whole takes the element stiffness of _element_stiffness(..., scaled=True), the cells "
                             "first; a cell matrix of _cell_matrices has the cells last")
        return stiffness.scale[:, None, None] * stiffness.matrix
    return stiffness


def _reference(cell_type: str, order: int | None = None):
    """`elements.reference_element` of ``cell_type`` and ``order``, one instance per (type, order) for every build."""
    key = (cell_type, order)
    if key not in _REFERENCES:
        _REFERENCES[key] = reference_element(cell_type, order)
    return _REFERENCES[key]


def _density(law, hypothesis):
    """The density of ``law`` under ``hypothesis``: the law itself, or its plane-stress form (one per law)."""
    if hypothesis != "plane_stress":
        return law
    if law not in _CONDENSED:
        _CONDENSED[law] = materials.plane_stress(law)
    return _CONDENSED[law]


class _Discrete(NamedTuple):
    """A block of discrete cells (`elements.discrete`), of trusses and beams (`elements.beam`) or of shells
    (`elements.shell`): one elements declaration, one cell type (and one material for trusses, beams and shells).
    ``formulation`` (``"spring"``, ``"point_mass"``, ``"truss"``, ``"beam"`` or ``"shell"``), ``cell_type``, ``cells``
    (global indices [n]), ``connectivity`` [n, k], ``keys`` ((keyword, named value), ...): the keywords given to the
    declaration, and ``material`` the name of the material of a block of trusses, beams or shells (None for springs and
    masses). The shells come first among ``topology.discrete``."""

    formulation: str
    cell_type: str
    cells: np.ndarray
    connectivity: np.ndarray
    keys: tuple
    material: str | None = None


class _Topology:
    """Static (host) part of a structure, compared by identity: jit hashes none of its arrays.

    Per block: ``references`` (the rule of the stiffness), ``full_references`` (the full rule: the mass, the
    gravity, the volumes; the same instance for a block in full integration), ``connectivities``, ``cells`` (global
    indices), ``spans`` ((start, stop) when the cells are a contiguous range, else None), ``hypotheses`` (the
    formulation of each block in the words of `elements.solid`: None for a solid, else a planar hypothesis),
    ``integrations`` (``"full"``, ``"reduced"`` or ``"bbar"``, that of the elements declaration of each block),
    ``laws``, ``densities``, ``linear`` (whether the law of the block is linear, `elements.materials._LINEAR`: its
    internal forces may be K_e u_e, `Structure._internal_force`), ``parameters`` (the names of the parameters of the
    law of each block, in the order of its signature), ``thickness_keys`` (the named value of the thickness of the
    block's elements declaration, or None). ``inverse``: the permutation from the cells of the blocks, concatenated,
    to the global cell order (None: the same order). ``dofmap`` (the
    prescribed dofs and those of the nodes of no cell eliminated), ``prescribed`` (bool [n_dofs], the dofs whose
    reactions are computed), ``contacts`` (the pairs, `model.contact`), ``contact_hypothesis`` (the measure of the
    contact facets), ``mesh``,
    ``tree``, ``declarations`` (a copy of those of the ``Setup``), ``places`` {key: place of the value}, ``checks``
    {key: (rule, indices)} (the thickness and the penalty positive on their region, the friction >= 0 on its slave
    nodes, rho and the damping >= 0, a nonzero normal; and under the tuple of the keys of the parameters of a law that
    has a check, ``("law", refusal, cells, material)``: an orthotropic stiffness positive definite on the cells of its
    material: `model._values.merged`), ``materials`` (the names used by the cells), ``material_laws`` (their laws),
    ``material_cells`` and ``material_inverse`` (their cells, and the
    permutation of their concatenation to the global order, None: the same), ``lifting`` [(key, nodes)] and
    ``lifting_dofs``, ``forces`` [(key, nodes, count or None)] and ``force_dofs``, ``pressures`` [(key, facet
    reference, nodes [f, n], cells [f])] (one per pressure and facet type: the facets and the cell of each),
    ``gravities`` [(key, cells, component)], ``dropped`` (the nodes of no cell), ``velocities`` [(key, nodes)] and
    ``velocity_dofs`` (the free dofs that each initial velocity gives, the first declaration of a dof holding it),
    ``relation_values`` [(key or None, nodes [equations])] (per group of equations of the relations, in their order:
    the named value of their second member and the node of the slave of each, where it is read; None: zero),
    ``relation_owners`` (the declaration of each group, for the messages), ``lifted`` (whether the lifting may be
    nonzero: imposed displacements, or relations whose slaves have prescribed masters or a value), ``driven``
    [(force key, nodes, component, master)] (the supports driven by a force: their nodes, kept by a reduced model, and
    the node of their master),
    ``damping`` (the names of the declarations that damp cells, the damping of the structure then the materials with a
    damping, in their order; None without one), ``damping_slots`` (the combinations that cells have: for each, the
    positions in ``damping`` of the declarations that add on its cells, alpha = their sum of ``mass``, beta of
    ``stiffness``) and ``damping_cells`` (the slot of every cell [n_cells], -1 for a cell of none; None when one slot
    takes every cell: C = alpha M + beta K), ``unheld`` (with contacts, the message
    of a body left free by its supports, which `analysis.static_analysis` raises; None when every body is
    held, or without contact), ``drive_holds`` (whether the masters of the supports driven by a force hold every body
    that the displacements do not: the contact and those forces hold it, which a reduced model takes).
    ``discrete`` (the `_Discrete` blocks of the springs and point masses, after the continuous blocks; ``n_cells``
    counts their cells too: the named values per cell are indexed by the global cell of the mesh).
    ``bonds`` (the pairing of each ``Setup.bond``, `model._bond.Bond`, task T05.3) and ``bonds_asked`` (what they ask of
    the prescribed values, `model._bond.Asked`; None: nothing).

    The declarations in a frame (``Setup.frame``, task T05.4; None or () without any): ``tangents`` (dofs [n, d], P
    [n, d, d]), the dofs of each node that a displacement holds in a frame and the projector on its admissible motions
    (`model._frames`); ``settling`` (`model._frames.settling`), the projection of a start on those of every relation
    (None: ``tangents`` is enough); ``frame_ties`` (entries [k], equations [k], coefficients [k]), the terms of the
    other relations on these nodes (the positions in ``dofs`` flattened, None without any): what they bring to the
    reactions; ``frames_asked`` (`model._bond.Asked`), what the directions held twice ask of the values; ``supports``
    (nodes [m], directions [m, d]), the translations held in a frame (the glyphs of the viewer); ``force_weights`` and
    ``velocity_weights``, beside ``forces`` and ``velocities`` (which then have one entry per global component of each
    component in a frame): the weights of each entry, None for one of the global axes; ``turned`` ((owner, frame
    declaration, nodes, axes), ...), the declarations in a cylindrical frame (`model._frames.moved`).

    The axes of the materials (``Setup.assign(..., frame=)``, task T03.4): ``material_frames`` (`_MaterialFrame`, one
    per frame that an assignment names, () without any) and ``cell_frames`` (per block, the position in
    ``material_frames`` of the frame of each of its cells [n_cells of the block], -1 for a cell without; None for a
    block of no such cell).

    The spins (``Setup.spin``, task T06.1): ``spins`` ((name, speed key, axis key or None, point key), ...), in their
    order (() without any); ``spin_cells`` (per continuous block, the index in ``spins`` of the spin of each of its
    cells [n_cells of the block], -1 for none, or None for a block of no spinning cell; None without a spin).
    """

    def __init__(self, **fields):
        self.tree = self.declarations = self.inverse = self.material_inverse = None
        self.places, self.checks, self.materials, self.material_cells, self.material_laws = {}, {}, (), (), ()
        self.lifting, self.forces, self.lifting_dofs, self.force_dofs = (), (), None, None
        self.pressures, self.gravities = (), ()
        self.velocities, self.velocity_dofs, self.damping, self.unheld = (), None, None, None
        self.drive_holds = False
        self.discrete = ()
        self.damping_cells = self.damping_slots = self.damping_global = None
        self.relation_values, self.relation_owners, self.driven = (), (), ()
        self.bonds, self.bonds_asked = (), None
        self.tangents = self.frame_ties = self.frames_asked = self.force_weights = self.velocity_weights = None
        self.turned, self.supports, self.settling = (), None, None
        self.material_frames, self.cell_frames = (), ()
        self.spins, self.spin_cells = (), None
        self.dropped = np.zeros(0, dtype=np.int64)
        self.__dict__.update(fields)
        if "lifted" not in fields:
            self.lifted = bool(self.lifting)
        self.n_cells = int(sum(c.shape[0] for c in self.cells) + sum(b.cells.shape[0] for b in self.discrete))
        self.spans = tuple((int(c[0]), int(c[-1]) + 1) if c.size and np.array_equal(c, np.arange(c[0], c[-1] + 1))
                           else None for c in self.cells)


class _MaterialFrame(NamedTuple):
    """A frame that an assignment names (``Setup.assign(..., frame=)``, task T03.4): its ``name`` and ``shape``
    (``"rectangular"`` or ``"cylindrical"``, `model._frames.SHAPES`) and the keys of its named values in the order of
    `model._frames.material_axes`: ``("<name>.axes",)``; ``("<name>.origin", "<name>.axis")`` in 3D,
    ``("<name>.origin",)`` in plane; () in axisymmetry (the axes of the model) and for a frame that the nodes take too
    (a displacement, a force, an initial velocity), whose numbers are then ``fixed``, in the same order (those of its
    declaration: the axes of the supports are numbers of the build)."""

    name: str
    shape: str
    keys: tuple
    fixed: tuple = ()



@register_pytree_node_class
class Structure:
    """A built model: cached cell geometry, assembler, dof numbering and named values. Built by `Setup.build`.

    A JAX pytree: pass it as an argument of a jitted function.

    Attributes
    ----------
    values : dict
        The declared named values, ``{"<declaration>.<keyword>": float64 array}``.
    geometry : tuple of (array, array)
        One ``(dN_dx [n_cells, n_points, n_nodes, d], dV [n_cells, n_points])`` per block of cells, d = `dim`. dV is the
        area in plane (the thickness, a value, multiplies it at the use) and carries 2 pi r in axisymmetry. The points
        are those of the rule of the stiffness (``topology.references``): the reduced one of a block in reduced
        integration.
    full_dV : tuple of array or None
        Per block in reduced integration, the weights dV of its full rule (``topology.full_references``: the mass, the
        gravity, `cell_volume`). None for a block in full integration, whose ``geometry`` serves.
    radii : tuple of array [n_cells, n_points] or None
        Per block, the radius of the quadrature points of the stiffness (axisymmetric). None otherwise.
    assembler : Assembler
        The scatter map of the element matrices.
    topology : _Topology
        Static data: the blocks, the `DofMap`, the contact pairs, the declarations.
    contact_geometry : tuple
        Per contact, the arrays of its pairs computed from the node coordinates. () without contact.
    load_geometry : tuple
        The integrals of the distributed loads, per unit thickness in plane: the area vectors int N_a n dS [f, n, d] of
        the facets of every entry of ``topology.pressures`` (`elements.surface.area_vectors`), then the nodal volumes
        int N_a dV [n_cells, n] of every block when the structure has a gravity, else ()
        (`elements.solid.nodal_volumes`).
    discrete_nodes : tuple of array [n_cells, k, d] or None
        Per block of ``topology.discrete``, the coordinates of the nodes of its cells (a spring: its direction and its
        length; a truss or a beam: its axis and its length). None for a point mass, () without discrete cells.
    cell_nodes : tuple of array [n_cells, n, d] or None
        Per block, the coordinates of the nodes of its cells, for a block with cells that spin (their centrifugal load).
        None for another, () without such a block.
    frame_points : tuple of array [n_cells, n_points, d] or None
        Per block, the coordinates of the points of ``geometry``, for a block with cells in a cylindrical frame of a
        material (``Setup.assign(..., frame=)``). None for another, () without such a frame.
    """

    def __init__(self, geometry: tuple, radii, assembler: Assembler, topology: _Topology, contact_geometry=(),
                 values=None, load_geometry=((), ()), full_dV=None, discrete_nodes=(), cell_nodes=(), frame_points=()):
        self.geometry = geometry
        self.radii = radii
        self.assembler = assembler
        self.topology = topology
        self.contact_geometry = contact_geometry
        self.load_geometry = load_geometry
        self.full_dV = (None,) * len(geometry) if full_dV is None else full_dV
        self.discrete_nodes = discrete_nodes
        self.cell_nodes = cell_nodes
        self.frame_points = frame_points
        self._values = values

    def tree_flatten(self) -> tuple:
        """Flatten for JAX: the geometry, the assembler and the values are the children, the topology is static.

        """
        return (self.geometry, self.radii, self.assembler, self.contact_geometry, self._values, self.load_geometry,
                self.full_dV, self.discrete_nodes, self.cell_nodes, self.frame_points), self.topology

    @classmethod
    def tree_unflatten(cls, topology: object, children: tuple) -> Structure:
        """Rebuild the structure from its static ``topology`` and its ``children`` (the pytree protocol of JAX).

        Parameters
        ----------
        topology : object
            The static part, as `tree_flatten` gave it.
        children : tuple
            The arrays, as `tree_flatten` gave them.
        """
        geometry, radii, assembler, contact_geometry, values, *others = children
        return cls(geometry, radii, assembler, topology, contact_geometry, values, *others)

    def with_nodes(self, nodes: jax.Array) -> "Structure":
        """Return the same structure on new node coordinates (differentiable in ``nodes``).

        Parameters
        ----------
        nodes : array [n_nodes, 3] or [n_nodes, 2]
            New coordinates (m in SI). A planar structure reads the first two columns.

        Returns
        -------
        Structure
            The contact pairs stay those of the build; their gaps, normals and weights, and the loads of the pressures
            and of the gravity, follow ``nodes``. The named values do not change.

        Notes
        -----
        Coordinates that move a `Setup.connection` or `Setup.bond` node off its reference, or turn a cylindrical
        `Setup.frame`, are refused: build again. Traced ones are not checked (a WARNING). See
        ``docs/guide/model.md#structurewith_nodes``.

        Examples
        --------
        >>> moved = structure.with_nodes(mesh.nodes * 1.01)
        """
        _connections.moved(self.topology, nodes)
        _bond.moved(self.topology.bonds, nodes)
        _frames.moved(self.topology.turned, nodes)
        geometry, radii, contact_geometry, load_geometry, full_dV, discrete_nodes, cells, points = _geometry(
            self.topology, nodes)
        _check_moved_shells(self.topology, discrete_nodes, self._values)
        return Structure(geometry, radii, self.assembler, self.topology, contact_geometry, self._values,
                         load_geometry, full_dV, discrete_nodes, cells, points)

    # -- what the structure is ----------------------------------------------------------------------------------
    @property
    def values(self) -> dict:
        """Return the named values ``{"<declaration>.<keyword>": array}`` of the declarations, in order.

        These are what every method and analysis takes when given no values. A new dict at each call. """
        return {key: self._values[key] for key in self.topology.places}     # a pytree sorts its keys

    @property
    def mesh(self) -> Mesh:
        """The mesh the structure was built on."""
        return self.topology.mesh

    @property
    def tree(self) -> ProductTree | None:
        """The product tree of the setup (`model.ProductTree`), None without one."""
        return self.topology.tree

    @property
    def dofmap(self) -> DofMap:
        """The numbering of the dofs (`assembly.DofMap`)."""
        return self.topology.dofmap

    @property
    def contacts(self) -> tuple:
        """Return the names of the contacts (`Setup.contact`), in declaration order; () without contact.

        """
        return tuple(p.contact for p in self.topology.contacts)

    @property
    def contact_nodes(self) -> np.ndarray:
        """Return the slave node of each contact pair [n_pairs] (host), contacts in declaration order.

        It is the order of the fields per pair of `ContactState`. See `contact_pairs`. """
        return np.concatenate([p.slave for p in self.topology.contacts]) if self.topology.contacts else \
            np.zeros(0, dtype=np.int64)

    def contact_pairs(self, name: str) -> slice:
        """Return the pairs of the contact ``name`` among the fields per pair of `ContactState`.

        Parameters
        ----------
        name : str
            Name of a contact (`Setup.contact`). A wrong name raises ``ValueError`` with the close names.

        Returns
        -------
        slice
            Static slice of the pair axis, in the contact order of declaration. Also valid on a reduced model, through
            ``reduced.structure``.

        Examples
        --------
        >>> pairs = structure.contact_pairs("rub")
        >>> force = result.contact.normal[pairs].sum()
        """
        if not isinstance(name, str):
            raise TypeError(f"contact_pairs: name is the name of a contact (a string), got {name!r}")
        start = 0
        for p in self.topology.contacts:
            if p.contact == name:
                return slice(start, start + p.slave.size)
            start += p.slave.size
        known = self.contacts
        raise ValueError(f"contact_pairs: no contact {name!r} in this structure (its contacts: {list(known)})" +
                         _regions.close_names(name, known))

    def __repr__(self) -> str:
        """Its counts and, per contact and per bond, what its pairing took (`model.contact._summary`,
        `model._bond.summary`, as the build says at INFO level); for the contacts, the counts alone where the summary
        cannot be read (`model.contact._summarizable`: a structure traced inside ``jax.jit``, abstract, batched by
        ``jax.vmap``, or without its named values)."""
        types = ", ".join(f"{conn.shape[0]} {t}" for t, conn in self.mesh.cells.items())
        dofmap = self.dofmap
        lines = [f"Structure of {self.mesh.n_nodes} nodes and {self.n_cells} cells ({types}): {dofmap.n_dofs} dofs, "
                 f"{dofmap.n_free} free; {len(self.topology.places)} named values"
                 + (f"; {len(self.contacts)} contact{'s' * (len(self.contacts) > 1)}" if self.contacts else "")]
        if self.topology.contacts and _contact._summarizable(self):
            lines.extend(_contact._summary(self))
        lines.extend(_bond.summary(bond) for bond in self.topology.bonds)
        return "\n".join(lines)

    @property
    def n_cells(self) -> int:
        """The number of cells of the structure."""
        return self.topology.n_cells

    @property
    def cell_volume(self) -> jax.Array:
        """Return the volume of every cell [n_cells], in the global cell order.

        The area times the thickness in plane and for shells, the whole revolution in axisymmetry; zero for springs,
        masses, trusses and beams. Differentiable in the coordinates. """
        volumes = [dV.sum(axis=1) for dV in self._weights(self._values, full=True)]
        for b, x in zip(self.topology.discrete, self.discrete_nodes):
            volumes.append(_shells_areas(x).sum(axis=1) * self._line_values(self._values, b, "thickness")[0]
                           if b.formulation == "shell" else jnp.zeros(b.cells.shape[0]))
        values, inverse = jnp.concatenate(volumes), self.topology.inverse
        return values if inverse is None else values[inverse]

    # -- the operators ------------------------------------------------------------------------------------------
    def stiffness(self, values: dict | None = None) -> SparseMatrix:
        """Return the stiffness K on the free dofs, as a `SparseMatrix` on the pattern of the structure.

        Parameters
        ----------
        values : dict, optional
            Named values (partial). Default: the declared ones. Use ``jax.vmap`` over independent values.

        Returns
        -------
        SparseMatrix
            With linear relations, ``T^T K T`` on the independent dofs. A spin gives ``K - K_s``. Differentiable in the
            values and the coordinates.

        Notes
        -----
        See ``docs/guide/model.md#structurestiffness``.

        Examples
        --------
        >>> K = structure.stiffness({"steel.E": 200e9})
        """
        return self.assembler.assemble(self._element_stiffness(self._params(values, "stiffness")))

    def mass(self, values: dict | None = None, *, lumped: bool = False) -> SparseMatrix:
        """Return the mass M on the free dofs, on the pattern of K.

        Parameters
        ----------
        values : dict, optional
            Named values (partial). The materials need ``rho``.
        lumped : bool, default False
            Lumped (diagonal) instead of consistent. ``.diagonal()`` gives the lumped masses.

        Returns
        -------
        SparseMatrix
            Carries the mass of every cell exactly. With linear relations, ``T^T M T``. Differentiable in the values and
            the coordinates.

        Notes
        -----
        Take the consistent mass for the modes of shells. See ``docs/guide/model.md#structuremass``. """
        if not isinstance(lumped, (bool, np.bool_)):
            raise TypeError(f"mass: lumped is True or False, got {lumped!r}")
        params = self._params(values, "mass")
        return self._lumped_mass(params) if lumped else self.assembler.assemble(self._element_mass(params))

    def damping(self, values: dict | None = None, *, lumped: bool = False) -> SparseMatrix | None:
        """Return the damping C on the free dofs, or None without a damping declaration.

        ``C = sum_cells (alpha_c M_c + beta_c K_c)``, from `Setup.damping` and the materials.

        Parameters
        ----------
        values : dict, optional
            Named values (partial), such as ``"damping.stiffness"``.
        lumped : bool, default False
            Use the lumped mass of `mass` in the mass term.

        Returns
        -------
        SparseMatrix or None
            Symmetric positive semidefinite. For complex modes pass ``C=structure.damping()`` to `modal_analysis`.

        Notes
        -----
        In a spin (`Setup.spin`) ``K_c`` is the elastic stiffness, without the spin softening.

        Examples
        --------
        >>> C = structure.damping({"damping.stiffness": 2e-5})
        """
        if not isinstance(lumped, (bool, np.bool_)):
            raise TypeError(f"damping: lumped is True or False, got {lumped!r}")
        return self._damping(self._params(values, "damping"), lumped=bool(lumped))

    def load(self, values: dict | None = None) -> jax.Array:
        """Return the load on the free dofs [n_free]: forces, pressures, gravity and imposed displacements.

        Parameters
        ----------
        values : dict, optional
            Named values (partial). Default: the declared ones.

        Returns
        -------
        jax.Array
            The equilibrium without contact is ``K u_f = f``. Linear in the pressures, gravities, ``rho`` and
            thicknesses; differentiable in the coordinates. Loads on prescribed dofs go to the reactions.

        Notes
        -----
        See ``docs/guide/model.md#structureload``.

        Examples
        --------
        >>> f = structure.load({"press.p": 2e6})
        """
        return self._load(self._params(values, "load"))

    def strain_energy(self, u: jax.Array, values: dict | None = None) -> jax.Array:
        """Return the strain energy W(u) of the nodal displacements ``u``, on every dof.

        Parameters
        ----------
        u : array [n_nodes, d]
            Displacements, the prescribed dofs included.
        values : dict, optional
            Named values (partial).

        Returns
        -------
        jax.Array
            A scalar. Its Hessian in the free dofs is `stiffness`; its gradient the internal force on every dof. A spin
            adds the centrifugal potential. Differentiable in the values, ``u`` and the coordinates.

        Notes
        -----
        See ``docs/guide/model.md#structurestrain_energy``. """
        u, params = self._called(u, values, "strain_energy")
        return self._energy(params, u)

    def contact_state(self, u: jax.Array, values: dict | None = None) -> ContactState:
        """Return the `ContactState` of the displacements ``u`` for the declared contacts.

        Parameters
        ----------
        u : array [n_nodes, d]
            Displacements, the prescribed dofs included.
        values : dict, optional
            Named values (partial): penalty, friction, gaps, rigid bodies, E, thickness.

        Returns
        -------
        ContactState
            Gaps, pressures, forces, energy, tractions, slips, statuses, normal and tangential forces, per pair (see
            `contact_pairs`). It has no history: one increment from rest to ``u``.

        Notes
        -----
        Multipliers of ``"augmented"`` and ``"lagrange"`` contacts are at rest. See
        ``docs/guide/model.md#structurecontact_state``. """
        u, params = self._called(u, values, "contact_state")
        if not self.topology.contacts:
            raise ValueError("contact_state: this structure has no contact (setup.contact(...))")
        return _contact._state(self, params, u, steady=True)

    def stress_state(self, u: jax.Array, values: dict | None = None, *, frame: str | None = None) -> StressState:
        """Return the `StressState`: stress and strain at the nodes and at the quadrature points, for ``u``.

        Parameters
        ----------
        u : array [n_nodes, d]
            Displacements, the prescribed dofs included.
        values : dict, optional
            Named values (partial).
        frame : {"material"}, optional
            Default None: the global axes. ``"material"``: the axes of the material of each cell (`Setup.assign`).

        Returns
        -------
        StressState
            Stress and strain [n_nodes, 3, 3] averaged over the cells around each node, and per block
            (``point_stress``). Differentiable.

        Notes
        -----
        Nodal means mix cells of different axes: read the points there. See
        ``docs/guide/model.md#structurestress_state``.

        Examples
        --------
        >>> state = structure.stress_state(result.displacement[-1], frame="material")
        """
        if frame is not None and frame != "material":
            raise ValueError(f"stress_state: frame= is None (the global axes) or 'material' (the axes of the material "
                             f"of each cell, Setup.assign(..., frame=)), got {frame!r}")
        u, params = self._called(u, values, "stress_state")
        return _stress._state(self, params, u, frame == "material")

    # -- the values ---------------------------------------------------------------------------------------------
    def _params(self, values, what: str) -> dict:
        """The parameters of a computation: the declared values with ``values`` in place (checked:
        `model._values.merged`)."""
        return self._merged(values, what)[0]

    def _merged(self, values, what: str, *, path=None, analysis: str = "static") -> tuple:
        """``(merged, normalized)``: the declared values with ``values`` in place, and ``values`` checked. ``path``: the
        path of the ``analysis``, whose values take the place of these (`_path`, which then checks that the bonds can
        join them, and that the supports in frames agree: ``values`` alone may not be what any increment takes)."""
        t = self.topology
        merged, given = _values.merged(self._values, t.places, values, self._sizes(), what, self._checks(values))
        self._agreed(merged, given, what, path=path, phased=analysis == "harmonic")
        return merged, given

    def _agreed(self, values, given, what: str, *, path=None, **options) -> None:
        """Refuse the ``values`` that the two faces of a bond, or the displacements of one node in several frames,
        cannot both take (`model._bond.agreed`, its ``options``); not those that a ``path`` replaces."""
        for asked in (self.topology.bonds_asked, self.topology.frames_asked):
            if asked is not None and not (isinstance(path, Mapping) and asked.reads(path)):
                _bond.agreed(asked, values, given, what, **options)

    def _checks(self, given) -> dict:
        """The rules of the ``given`` values (``topology.checks``), the limit of the thickness of the curved shells that
        of the coordinates of this structure: those of the build unless `with_nodes` moved it (none on traced ones)."""
        t = self.topology
        out = t.checks
        curved = [b for b in t.discrete if b.cell_type in shell.CURVED]
        for key in {dict(b.keys)["thickness"] for b in curved} & set(given if isinstance(given, Mapping) else ()):
            rule = _moved_thickness(t, self.discrete_nodes, key)
            if rule is not None:
                out = {**out, key: rule}
        return out

    def _path(self, path, given, what: str, *, analysis: str = "static") -> dict:
        """The values of a ``path`` of the analysis ``analysis`` (`_ANALYSES`: ``"static"``, ``"transient"`` or
        ``"harmonic"``), checked slice by slice (`model._values.stepped`: a leading axis of the increments of a load
        path, of the instants of a transient analysis or of the frequencies of a harmonic one, their reserved key,
        ``"time"`` or ``"frequency"``, taken out by the analysis). Refused: the keys of ``given`` (the values given
        beside the path), and the values that stay the same along it: those of the materials and of the elements
        declarations, which enter K (but rho on a load path, where it enters the gravity alone); in time and in
        frequency also rho (M) and those of the damping (C); those of the initial velocities (the start of a transient
        analysis, which the others do not take); in a static or a transient analysis the phases of the loads
        (``"<load>.phase"``, `Setup.force`: values of a harmonic analysis, the others take the amplitudes). In time
        and in frequency, an empty path (the instants or the frequencies alone) gives {}."""
        if analysis not in _ANALYSES:
            raise ValueError(f"_path: analysis is one of {tuple(_ANALYSES)}, got {analysis!r}")
        t = self.topology
        step = _ANALYSES[analysis]
        sweep = "give it in values (jax.vmap over values for a sweep)"
        fixed = {}
        spun = self._spun_materials()
        for d in (t.declarations or {}).values():
            for keyword in d.values:
                key = f"{d.name}.{keyword}"
                if d.kind == "spin":
                    fixed[key] = (f"the spin {d.name!r} is steady, the same at every {step} (a speed that varies, the "
                                  f"Euler force, is not in dyna_jax): {sweep.replace('a sweep', 'several speeds')}")
                elif d.kind == "damping" or (d.kind == "material" and keyword in _DAMPED):
                    fixed[key] = (f"a value of the {d.kind} {d.name!r} enters C, the same at every {step}: {sweep}"
                                  if analysis != "static" else f"a static analysis takes no damping ({key})")
                elif d.kind == "material" and keyword == "rho" and d.name in spun and analysis == "static":
                    fixed[key] = (f"the density of the material {d.name!r} enters K - K_s, the stiffness of its cells "
                                  f"that spin, the same at every {step}: {sweep}")
                elif d.kind in _LOADS and keyword == _PHASE:
                    if analysis != "harmonic":
                        fixed[key] = (f"the phase of the load {d.name!r} is a value of a harmonic analysis "
                                      f"(dj.analysis.harmonic_analysis): a {analysis} analysis takes the amplitudes")
                elif d.kind in ("material", "elements") and not (d.kind == "material" and keyword == "rho"):
                    fixed[key] = f"a value of the {d.kind} {d.name!r} enters K, the same at every {step}: {sweep}"
                elif d.kind == "frame":                  # the axes of a material (task T03.4): its only values
                    fixed[key] = (f"the axes of the frame {d.name!r} are those of a material, they enter K, the same "
                                  f"at every {step}: {sweep}")
                elif d.kind == "material" and analysis != "static":
                    fixed[key] = (f"the density of the material {d.name!r} enters M, the same at every {step}: "
                                  f"{sweep}")
                elif d.kind == "initial_velocity":
                    fixed[key] = (f"the initial velocity {d.name!r} is that of the start: {sweep}"
                                  if analysis == "transient" else
                                  f"a {analysis} analysis takes no initial velocity (the initial_velocity "
                                  f"{d.name!r})")
        if analysis != "static" and isinstance(path, Mapping) and not path:
            return {}
        steps = _values.stepped(t.places, path, self._sizes(), what, t.checks, fixed, tuple(given))
        self._agreed({**self._values, **given, **steps}, steps, what, stepped=steps, phased=analysis == "harmonic")
        return steps

    def _spun_materials(self) -> set:
        """The names of the materials of the cells that spin (``Setup.spin``): their rho enters K - K_s. Static
        (host)."""
        t = self.topology
        if not t.spins:
            return set()
        spinning = np.concatenate([cells[index >= 0] for cells, index in zip(t.cells, t.spin_cells)
                                   if index is not None])
        return {m for m, cells in zip(t.materials, t.material_cells) if np.isin(cells, spinning).any()}

    def _phased(self, params, only: str | None = None) -> tuple:
        """``(cos, sin)``: two copies of the merged values ``params`` where each amplitude of a load declaration
        (`_LOADS`: ``"<load>.x"``, ``"<load>.p"``, ``"<load>.z_force"``, the second member ``"<constraint>.value"``
        of a relation..., `_amplitudes`) is multiplied by cos and by sin of its phase ``"<load>.phase"`` (a declaration
        without phase, a constraint: 1 and 0), so that the complex amplitudes of a harmonic
        analysis, linear in them, are f = ``_external(cos) + i _external(sin)`` and u_p = ``_lifting(cos) + i
        _lifting(sin)`` (the load A cos(omega t + phi) = Re(A e^{i phi} e^{i omega t})). The other values (rho, those
        of K, M and C) are untouched. ``only``: the name of one load declaration, the amplitudes of the others zero
        (the response to that input alone)."""
        cos, sin = dict(params), dict(params)
        for d in (self.topology.declarations or {}).values():
            if d.kind not in _LOADS:
                continue
            phase = params.get(f"{d.name}.{_PHASE}")
            for keyword in _amplitudes(d):
                key = f"{d.name}.{keyword}"
                amplitude = jnp.asarray(params[key])
                if only is not None and d.name != only:
                    cos[key] = sin[key] = jnp.zeros_like(amplitude)
                elif phase is None:
                    sin[key] = jnp.zeros_like(amplitude)
                else:
                    cos[key], sin[key] = amplitude * jnp.cos(phase), amplitude * jnp.sin(phase)
        return cos, sin

    def _sizes(self) -> dict:
        """The sizes of the places of the named values (`model._values.merged`)."""
        t = self.topology
        return {"cell": t.n_cells, "node": t.dofmap.n_nodes, "vector": t.dofmap.dimension}

    def _called(self, u, values, what: str) -> tuple:
        """``(u, params)`` of a method of a displacement field, called ``(u, values=None)``."""
        return self._displacements(u), self._params(values, what)

    def _per_cell(self, params: dict, name: str, absent=None) -> jax.Array:
        """The parameter ``name`` of the material of every cell [n_cells] (global order), from the values
        ``"<material>.<name>"`` (a number, or one value per cell); ``absent``: the value of the cells of the
        materials without one (None: they are refused)."""
        t = self.topology
        missing = [m for m in t.materials if f"{m}.{name}" not in params]
        if missing and absent is None:
            raise ValueError(f"the materials {missing} have no {name} (setup.material(name, ..., {name}=...))")
        pieces = [_values.take(params[f"{m}.{name}"], cells) if m not in missing else
                  jnp.full(cells.shape, absent, dtype=jnp.float64) for m, cells in zip(t.materials, t.material_cells)]
        return self._from_materials(pieces)

    def _from_materials(self, pieces: list) -> jax.Array:
        """The values of the cells of the materials, one [n_cells of the material] piece each (in the order of
        ``topology.materials``), in the global cell order."""
        t = self.topology
        values = pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces) if pieces else jnp.zeros(0)
        values = _with_discrete(values, t, materials=True)     # the cells of no material, last: zero
        return values if t.material_inverse is None else values[t.material_inverse]

    def _block_values(self, params: dict, name: str) -> list:
        """The parameter ``name`` of every cell of every block, [n_cells of the block] each."""
        return self._blocks(self._per_cell(params, name))

    def _law_values(self, params: dict) -> list:
        """The parameters of the law of every block, one tuple per block of [n_cells of the block] arrays, in the
        order of the signature of its law (``topology.parameters``): ``(E, nu)``, or the nine of an orthotropic
        material. The cells of a material whose law does not take a parameter are given 1 for it, never read (a finite
        number, so that ``jax_debug_nans`` sees only real NaN); a material whose law takes it and that has no value is
        refused, as by `_per_cell`."""
        t = self.topology
        fields = {}
        for name in dict.fromkeys(name for block in t.parameters for name in block):
            takes = [name in materials._parameters(law) for law in t.material_laws]
            missing = [m for m, wanted in zip(t.materials, takes) if wanted and f"{m}.{name}" not in params]
            if missing:
                raise ValueError(f"the materials {missing} have no {name} (setup.material(name, ..., {name}=...))")
            pieces = [_values.take(params[f"{m}.{name}"], cells) if wanted else
                      jnp.ones(cells.shape, jnp.float64) for m, cells, wanted in zip(t.materials, t.material_cells,
                                                                                     takes)]
            fields[name] = self._blocks(self._from_materials(pieces))
        return [tuple(fields[name][b] for name in block) for b, block in enumerate(t.parameters)]

    def _blocks(self, values) -> list:
        """A field of the cells [n_cells] (global order) split by block."""
        return [values[span[0]:span[1]] if span is not None else values[cells]
                for cells, span in zip(self.topology.cells, self.topology.spans)]

    def _global(self, values) -> jax.Array:
        """The values of the cells of the blocks, concatenated, in the global cell order."""
        values = _with_discrete(values, self.topology)
        return values if self.topology.inverse is None else values[self.topology.inverse]

    def _young(self, params) -> jax.Array:
        """The modulus E of every cell [n_cells], global order, of the penalty of the contact pairs, kappa = c E / h:
        E of an isotropic material, the mean of Ex, Ey and Ez of an orthotropic one (`elements.materials._MODULI`)."""
        t = self.topology
        pieces = []
        for m, cells, law in zip(t.materials, t.material_cells, t.material_laws):
            if law not in materials._MODULI:
                raise ValueError(f"the law {law.__name__!r} of the material {m!r} has no modulus for the penalty of "
                                 "the contact: add the parameters whose mean it is to elements.materials._MODULI")
            moduli = [jnp.asarray(params[f"{m}.{name}"]) for name in materials._MODULI[law]]
            modulus = moduli[0] if len(moduli) == 1 else sum(moduli[1:], moduli[0]) / len(moduli)
            pieces.append(_values.take(modulus, cells))
        return self._from_materials(pieces)

    def _block_thickness(self, params) -> list:
        """The thickness of the cells of every block [n_cells of the block], None for a block without one (3D,
        axisymmetric)."""
        return [None if key is None else _values.take(params[key], cells)
                for key, cells in zip(self.topology.thickness_keys, self.topology.cells)]

    def _cell_thickness(self, params):
        """The thickness of every cell [n_cells] (global order), None when no block has one."""
        if all(key is None for key in self.topology.thickness_keys):
            return None
        return self._global(jnp.concatenate(self._block_thickness(params)))

    def _weights(self, params, *, full: bool = False) -> list:
        """The integration weights of every block [n_cells, n_points], times the thickness in plane: those of the rule
        of the stiffness (``geometry``), or with ``full`` those of the full rule (``full_dV`` of a block in reduced
        integration, the ``geometry`` dV of the others): the mass, the gravity, `cell_volume`."""
        weights = [dV if not full or extra is None else extra for (_, dV), extra in zip(self.geometry, self.full_dV)]
        return [dV if thickness is None else dV * thickness[:, None]
                for dV, thickness in zip(weights, self._block_thickness(params))]

    def _means(self) -> list:
        """The mean of the shape-function gradients over each cell [n_cells, n_nodes, 3] of every block in mean
        dilatation (``integration="bbar"``: `elements.solid._mean_gradients` of its geometry), None for the
        others."""
        return [solid._mean_gradients(dN_dx, dV) if integration == "bbar" else None
                for (dN_dx, dV), integration in zip(self.geometry, self.topology.integrations)]

    def _hoops(self) -> list:
        """The hoop-strain operator N_a / r of every block at its points (axisymmetric), None otherwise."""
        if self.radii is None:
            return [None] * len(self.geometry)
        return [ref.N[None] / r[..., None] for ref, r in zip(self.topology.references, self.radii)]

    def _frames(self, params) -> list:
        """The axes of the material of every block (the axes x_m, y_m, z_m as columns, in the global axes:
        `model._frames.material_axes`), for a block with cells in a frame (``Setup.assign(..., frame=)``, task T03.4):
        R [n_cells of the block, 3, 3], one per cell, or [n_cells, n_points, 3, 3], one per point of its rule, in a
        block with cells in a cylindrical frame (``frame_points``); the identity for its cells without frame; None for
        a block without such a cell (every block in a model without). From the named
        values ``params`` and, for a cylindrical frame, the points of the cells (``frame_points``, which follow
        `with_nodes`): differentiable in both. Given to the kernels of the law by ``frame=`` wherever its parameters
        are (`_law_values`)."""
        t = self.topology
        n = len(self.geometry)
        if not t.material_frames:
            return [None] * n
        mode = "axisymmetric" if "axisymmetric" in t.hypotheses else "solid" if t.dofmap.dimension == 3 else "planar"
        points = self.frame_points or (None,) * n
        out = []
        for index, x in zip(t.cell_frames, points):
            if index is None:
                out.append(None)
                continue
            shape = (index.size, 3, 3) if x is None else (index.size, x.shape[1], 3, 3)
            R = None
            for k in np.unique(index[index >= 0]):
                f = t.material_frames[k]
                mine = np.flatnonzero(index == k)
                # On its own cells only: a point on its axis of a cell of the block not in it would give NaN axes,
                # which the gradient of a selection multiplies by zero, NaN still.
                at = x if x is None or mine.size == index.size else x[mine]
                values = tuple(params[key] for key in f.keys) if f.keys else tuple(map(jnp.asarray, f.fixed))
                axes = jnp.broadcast_to(_frames.material_axes(f.shape, mode, values, at), (mine.size, *shape[1:]))
                if mine.size == index.size:
                    R = axes
                    continue
                base = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), shape) if R is None else R
                R = base.at[mine].set(axes)
            out.append(R)
        return out

    # -- the computations ---------------------------------------------------------------------------------------
    def _element_stiffness(self, params, blocks=None, *, scaled: bool = False, spun: bool = True) -> list:
        """The element stiffness matrices, one [n_cells, d n, d n] array per block (`stiffness` assembles them);
        ``blocks`` (a bool per block, None: all), those computed, None for the others.

        With ``scaled`` (the analyses in time: task P12), a block whose law has a scale (`elements.materials._SCALES`:
        E of the isotropic law, psi(eps; E, nu) = E psi(eps; 1, nu)) gives a `_Scaled`: its K_e at the unit scale,
        computed with ``jnp.ones`` in place of E (never a value drawn from E: ``E / E`` or ``where(..., E)`` would be
        batched), and E of each cell, K_e = E_c K_e(1) to the round-off (3e-16 of the largest entry, measured). Under
        ``jax.vmap`` over E (or rho), the unit K_e is not batched: one for the batch (`_cell_matrices`,
        `analysis._explicit._cells_square`); over nu, a thickness or the coordinates, it is batched by JAX, one per
        case, as without ``scaled``. The other blocks give their K_e. One call of `solid._stiffness_matrices` per
        block either way; ``_whole`` makes the K_e of an entry (the assembly of K and C). The cells of a spin give
        K_e - K_s (`_softened`); with ``spun`` False their elastic K_e (that of the damping, `_damping`)."""
        t = self.topology
        blocks = (True,) * len(self.geometry) if blocks is None else blocks
        parts = zip(self.geometry, self._weights(params), self._law_values(params), t.densities, self._hoops(),
                    self._means(), t.laws, t.parameters, blocks, self._frames(params),
                    t.spin_cells or (None,) * len(blocks))
        out = []
        for (dN_dx, _), dV, parameters, density, hoop, mean, law, names, wanted, R, spin in parts:
            name = materials._SCALES.get(law) if scaled and spin is None else None     # K_e - K_s has no scale
            if not wanted or name is None:
                out.append(solid._stiffness_matrices(dN_dx, dV, parameters, density, hoop, mean, frame=R) if wanted
                           else None)
                continue
            i = names.index(name)
            scale = parameters[i]
            unit = (*parameters[:i], jnp.ones(scale.shape, scale.dtype), *parameters[i + 1:])
            out.append(_Scaled(solid._stiffness_matrices(dN_dx, dV, unit, density, hoop, mean, frame=R), scale))
        return (self._softened(params, out) if spun else out) + self._discrete_stiffness(params)

    def _softened(self, params, matrices: list) -> list:
        """The element stiffness ``matrices`` of the continuous blocks (None where not computed) minus the spin
        softening K_s of their spinning cells (`_spin_matrices`, task T06.1): the stiffness of the model in its
        rotating frame, K - K_s, never scaled (`_Scaled`); ``matrices`` themselves without a spin."""
        if not self._spins:
            return matrices
        return [K_e if K_s is None or K_e is None else K_e - K_s
                for K_e, K_s in zip(matrices, self._spin_matrices(params))]

    def _cell_matrix_bytes(self, linear=None) -> int:
        """The bytes of the cell matrices of the linear blocks (``linear``, one bool per continuous block: those that
        have them; None: ``topology.linear``), 8 n_cells (d n)^2 each, from the static shapes (with those of the
        discrete cells, (w n)^2 each: `_width`)."""
        d = self.topology.dofmap.dimension
        linear = self.topology.linear if linear is None else linear
        return sum(8 * conn.shape[0] * (d * conn.shape[1]) ** 2
                   for conn, wanted in zip(self.topology.connectivities, linear) if wanted) + \
            sum(8 * b.cells.shape[0] * (self._width(b) * b.connectivity.shape[1]) ** 2 for b in self.topology.discrete)

    def _cell_matrices(self, params, stiffness=None) -> tuple:
        """The cell matrices of an analysis, one entry per block, then one per discrete block (its K_e: shells, trusses,
        beams, springs; a point mass zeros): the element stiffness of the cells of a block of a
        linear law (``topology.linear``), whose internal forces are then K_e u_e (`_internal_force`), the cells last,
        [d n, d n, n_cells] (the reads of the product coalesced on the GPU, vectorized over the cells on the CPU:
        with the equilibrium of the cells, 4.2 to 6.0 times faster than [n_cells, d n, d n] on the GPU from 55 000 to
        418 000 dofs, 1.9 times on the CPU at 55 000, 1.35 times slower at 1200, measured on a hex8 beam), None for
        the others; every entry None when those of the linear blocks take more than `_CELL_MATRIX_BYTES`
        (`_cell_matrix_bytes`, said at INFO level: every block then takes the gradient of its energy). A block whose
        law has a scale (`elements.materials._SCALES`: E of the isotropic law) gives a `_Scaled`, its K_e at the unit
        scale (the cells last) and E of each cell: its forces are E_c (K_e(1) u_e) (task P12). ``stiffness``: the
        element stiffness of every block when the caller has it (`_element_stiffness` with ``scaled``, [n_cells, d n,
        d n] or `_Scaled`, shared with K, C and the stable step), else those of the linear blocks are computed so.
        Computed in the traced function from ``params`` and the geometry: differentiable in the values and the
        coordinates (`with_nodes`), never a constant of the compiled program. Under ``jax.vmap`` over values that
        enter K: one K_e per case, but over E (and rho) alone one unit K_e for the batch, E per case."""
        linear = self.topology.linear + (True,) * len(self.topology.discrete)
        if self._spins:                     # K_e - K_s does not vanish on a translation: the gradient of the energy
            linear = tuple(wanted and spin is None for wanted, spin in zip(self.topology.linear,
                                                                          self.topology.spin_cells)) + \
                (True,) * len(self.topology.discrete)
        if not any(linear):
            return (None,) * len(linear)
        size = self._cell_matrix_bytes(linear[:len(self.geometry)])        # the blocks that spin have none
        if size > _CELL_MATRIX_BYTES:
            _log.info("cell matrices: %.3g GB > %.3g GB (_CELL_MATRIX_BYTES): the internal forces by the strain "
                      "energy", size / 1e9, _CELL_MATRIX_BYTES / 1e9)
            return (None,) * len(linear)
        stiffness = self._element_stiffness(params, linear[:len(self.geometry)], scaled=True) if stiffness is None \
            else stiffness

        def last(K_e):                                                  # the cells last
            if isinstance(K_e, _Scaled):
                return _Scaled(jnp.transpose(K_e.matrix, (1, 2, 0)), K_e.scale, last=True)
            return jnp.transpose(K_e, (1, 2, 0))

        return tuple(last(K_e) if wanted else None for K_e, wanted in zip(stiffness, linear))

    def _internal_force(self, params, u, cells=None, weights=None, spun: bool = True) -> jax.Array:
        """The internal forces K u on every dof [n_nodes, d] of the nodal displacements ``u`` [n_nodes, d] of every
        dof (the prescribed ones included: on the free rows the coupling to the imposed displacements, on the
        prescribed ones the reactions): the gradient of the strain energy (`_energy`). Block by block: K_e u_e of the
        cell matrices ``cells`` (`_cell_matrices`: [d n, d n, n_cells] or None per block; the product an einsum on the
        GPU, a product and a sum over the dofs of the cell on the CPU, `_cell_products`), scattered on the
        nodes of the cells, or the gradient of the energy of the block where its entry is None; ``cells`` None, the
        gradient of the energy everywhere (bit for bit the computation without cell matrices). With ``weights`` (one
        value per cell of every block, [n_cells of the block] each), the force of each cell times its weight (the
        gradient of `_energy` with ``weights``: the stiffness term of the damping, `_damping_force`). An entry
        `_Scaled` (the unit K_e of a law with a scale and E of each cell) gives E_c (K_e(1) u_e): the scale times the
        weight multiplies the product of each cell, after it and before its equilibrium (a scalar per cell: it
        commutes with both), so that under ``jax.vmap`` over E one unit K_e serves the batch (task P12).

        Both are equal to the round-off (they sum in another order) for a linear law in small strain, K_e and the
        energy taking the same geometry, kinematics (``hoop``, ``mean``) and law: a term added to `_energy` alone
        (an initial strain) is not seen by K_e and must be added here too (``tests/test_cell_matrices.py`` checks
        the two against each other on every kind of block). A translation is no strain (on the axial component alone
        in axisymmetry, where a radial one strains): the product takes the displacements of each cell relative to its
        first node, so that a translation gives exactly zero, and the cell is put in equilibrium, the mean of the
        forces of its nodes taken out of each, as the energy keeps them to its round-off (sum_a dN_a = 0 times the
        stress). K_e u_e alone carries the round-off of K_e times the whole u, the rigid motion included: the momentum
        of a free body thrown drifted by 2.8e-11 of itself (3.4e-15 by the energy), the derivative in E through 10 000
        explicit steps with impacts was 2.4e-2 away from finite differences (4.4e-6 by the energy, tolerance 1e-4);
        the force of the first node taken as minus the sum of the others put 19 roundings on it in a hex20 (the
        multipliers of an augmented contact at contact_tol 1e-12 no longer converged). Differentiable in ``params``
        (through K_e), ``u`` and the coordinates. ``spun`` False: without the spin softening of the cells of a spin
        (`_energy`; they have no cell matrices), the elastic K of the damping."""
        n = len(self.geometry)
        dim = self.dofmap.dimension
        every = weights is None
        cells = (None,) * n if cells is None else tuple(cells)
        cells, discrete_cells = cells[:n], cells[n:]         # those of the discrete blocks last (`_cell_matrices`)
        discrete_cells = discrete_cells if every and any(K_e is not None for K_e in discrete_cells) else ()
        weights = [None] * n if weights is None else weights
        energy = tuple(K_e is None for K_e in cells)
        if all(energy) and not discrete_cells:
            return jax.grad(self._energy, argnums=1)(params, u, None if every else weights, None, spun)
        out = jax.grad(self._energy, argnums=1)(params, u, weights, energy, spun) if any(energy) else \
            jnp.zeros_like(u)
        for b, K_e in zip(self.topology.discrete, discrete_cells):      # the shells, the beams, the springs: K_e u_e
            if b.formulation != "point_mass":
                width = self._width(b)
                f = _cell_products(K_e, u[b.connectivity][..., :width].reshape(b.cells.shape[0], -1))
                out = out.at[b.connectivity, :width].add(f.reshape(b.connectivity.shape + (width,)))
        if every and self.topology.discrete and not discrete_cells:      # or the gradient of their energy
            out = out + jax.grad(self._discrete_energy, argnums=1)(params, u)
        for conn, K_e, w, hypothesis in zip(self.topology.connectivities, cells, weights, self.topology.hypotheses):
            if K_e is None:
                continue
            if isinstance(K_e, _Scaled):                                    # E_c (K_e(1) u_e): the scale after
                K_e, scale = K_e
                w = scale if w is None else w * scale
            u_e = u[conn] if dim == u.shape[-1] else u[conn][..., :dim]     # [n_cells, n, d]: the translations
            rigid = jnp.ones(u_e.shape[-1], u.dtype) if hypothesis != "axisymmetric" else \
                jnp.asarray([0.0, 1.0], u.dtype)                              # the components of a translation
            u_e = u_e - u_e[:, :1] * rigid                                  # relative to the first node: exact
            f = _cell_products(K_e, u_e.reshape(conn.shape[0], -1)).reshape(u_e.shape)   # node-major
            f = f if w is None else w[:, None, None] * f
            f = f - jnp.mean(f, axis=1, keepdims=True) * rigid                       # the cell in equilibrium
            out = out.at[conn].add(f) if dim == u.shape[-1] else out.at[conn, :dim].add(f)
        return out

    def _element_mass(self, params, rho=None) -> list:
        """The element consistent mass matrices, one [n_cells, d n, d n] array per block (`mass` assembles them), by the
        full rule of each block; ``rho`` the density of the cells of every block ([n_cells of the block] each), None:
        that of ``params``."""
        rho = self._block_values(params, "rho") if rho is None else rho
        return [solid._mass_matrices(ref, dV, r) for ref, dV, r in zip(
            self.topology.full_references, self._weights(params, full=True), rho)] + self._discrete_mass(params)

    def _densities(self, params, absent=None) -> list:
        """rho dV at the points of the full rule of every block [n_cells, n_points] (the thickness in plane, 2 pi r in
        axisymmetry): the measure of the mass. ``absent``: the rho of a material without one (`_per_cell`; the
        spins, whose build gives one to the materials of their cells), else refused."""
        rho = self._block_values(params, "rho") if absent is None else \
            self._blocks(self._per_cell(params, "rho", absent=absent))
        return [rho[:, None] * dV for dV, rho in zip(self._weights(params, full=True), rho)]

    def _cell_masses(self, params, rho=None) -> list:
        """The lumped mass of every node of every cell, one [n_cells, n_nodes of the cell] array per block (`mass` with
        ``lumped=True``): the row sums of the consistent mass of a linear cell, rho int N_a dV; the diagonal of that
        of a quadratic cell, rho int N_a^2 dV, times the mass of the cell over the sum of that diagonal: rho times
        int N_a^2 dV int dV / sum_b int N_b^2 dV, the ratio of its geometry alone (rho is one per cell, and may be
        zero). ``rho`` the density of the cells of every block ([n_cells of the block] each), None: that of
        ``params``."""
        out = []
        rho = self._block_values(params, "rho") if rho is None else rho
        blocks = zip(self.topology.full_references, self._weights(params, full=True), rho)
        for ref, dV, rho in blocks:
            if ref.name not in _LINEAR:                                          # a linear cell: the row sums
                out.append(rho[:, None] * jnp.einsum("qa,cq->ca", ref.N, dV))
                continue
            squares = jnp.einsum("qa,cq->ca", ref.N ** 2, dV)                    # int N_a^2 dV, positive
            out.append((rho * jnp.sum(dV, axis=1) / jnp.sum(squares, axis=1))[:, None] * squares)
        return out

    def _lumped(self, params, weights=None) -> jax.Array:
        """The lumped mass of every dof [n_nodes, dofs_per_node] (`mass` with ``lumped=True``): on the translations the
        sum of the shares of the cells of the node (`_cell_masses`), the point masses and rho A L / 2 of the trusses
        and beams, rho t int N_a dA of the shells (their diagonal scaled to the mass of the cell on the quad8 and tri6),
        zero on the nodes of no cell; on the rotations the inertias of the
        point masses (task T04.3) and the shares of the sections of the beams (`elements.beam.lumped_mass`, task T04.6)
        and of the shells (`elements.shell.mass_matrix`, task T04.4); with ``weights`` (one value
        per cell of every block, [n_cells of the block] each), each share times the weight of its cell (the discrete
        cells, in no damping of a material, left out)."""
        masses = jnp.zeros(self.topology.dofmap.n_nodes)
        every = weights is None
        weights = [None] * len(self.geometry) if weights is None else weights
        for conn, m, w in zip(self.topology.connectivities, self._cell_masses(params), weights):
            masses = masses.at[conn].add(m if w is None else w[:, None] * m)
        point = [b for b in self.topology.discrete if b.formulation == "point_mass"] if every else []
        for b in point:                                # the point masses: in no damping of a material
            if "mass" in dict(b.keys):
                masses = masses.at[b.connectivity[:, 0]].add(_values.take(params[dict(b.keys)["mass"]], b.cells))
        lines = [(b, x) for b, x in zip(self.topology.discrete, self.discrete_nodes)
                 if b.formulation in beam.CELLS] if every else []
        turning = []                                   # the trusses and beams, in no damping of a material either
        for b, x in lines:
            rho, A, Iy, Iz = self._line_values(params, b, "rho", "area", "inertia_y", "inertia_z")
            if b.formulation == "truss":
                half = rho * A * _lengths(x) / 2.0
            else:                                      # [n_cells, 2 nodes, 6]: rho A L / 2, then the rotations
                node = _beams_lumped(x, params[dict(b.keys)["orientation"]], rho, A, Iy, Iz)
                half = node[:, 0, 0]
                turning.append((b.connectivity, node[..., 3:]))
            masses = masses.at[b.connectivity].add(half[:, None])
        for b, x in zip(self.topology.discrete, self.discrete_nodes):
            if every and b.formulation == "shell":             # [n_cells, n nodes, 6]: the translations, the rotations
                node = _shells_mass(x, *self._line_values(params, b, "rho", "thickness", "drilling"), True)
                masses = masses.at[b.connectivity].add(node[..., 0])
                turning.append((b.connectivity, node[..., 3:]))
        dim = self.dofmap.dimension
        out = jnp.broadcast_to(masses[:, None], (masses.shape[0], dim))
        if self.dofmap.dofs_per_node == dim:
            return out
        inertias = jnp.zeros((masses.shape[0], 3))                 # the rotations: the inertias of the point masses
        for b in point:
            _, inertia = self._point_mass(params, b)
            inertias = inertias.at[b.connectivity[:, 0]].add(inertia)
        for conn, inertia in turning:                              # and those of the sections of the beams and shells
            inertias = inertias.at[conn].add(inertia)
        return jnp.concatenate([out, inertias], axis=1)

    def _point_mass(self, params, b) -> tuple:
        """``(m, I)`` of the point masses of the discrete block ``b``: the mass [n_cells] (zero when not given) and
        the inertias [n_cells, 3] about the global axes (zero when not given)."""
        keys = dict(b.keys)
        m = _values.take(params[keys["mass"]], b.cells) if "mass" in keys else jnp.zeros(b.cells.shape)
        zero = jnp.zeros(b.cells.shape)
        inertia = jnp.stack([_values.take(params[keys[k]], b.cells) if k in keys else zero
                             for k in ("inertia_x", "inertia_y", "inertia_z")], axis=-1)
        return m, inertia

    def _lumped_mass(self, params, weights=None) -> SparseMatrix:
        """The lumped mass on the free dofs, diagonal on the pattern of K (`mass` with ``lumped=True``); with
        ``weights`` (per block, `_lumped`) that of the cells weighed. With linear relations T^T M_L T, assembled as
        the diagonal element matrices of the lumped masses of the cells (`_cell_masses`): diagonal when no slave has
        two masters (``DofMap._diagonal_lumping``)."""
        if self.dofmap._relations is not None:
            d = self.dofmap.dimension
            every = weights is None
            weights = [None] * len(self.geometry) if weights is None else weights
            matrices = []
            for m, w in zip(self._cell_masses(params), weights):
                m = m if w is None else w[:, None] * m
                diagonal = jnp.repeat(m, d, axis=1)                              # [n_cells, d n], node-major
                matrices.append(diagonal[:, :, None] * jnp.eye(diagonal.shape[1]))
            # the discrete cells: point masses diagonal already, springs zero, trusses, beams and shells their lumped
            # mass (none in the damping of a material)
            masses = self._discrete_mass(params, lumped=True)
            matrices += masses if every else [jnp.zeros_like(m) for m in masses]
            return self.assembler.assemble(matrices)
        pattern = self.assembler.pattern
        masses = self.dofmap.restrict(self._lumped(params, weights))
        return SparseMatrix(jnp.where(pattern.rows == pattern.cols, masses[pattern.rows], 0.0), pattern)

    def _inertia(self, params, a, *, lumped: bool = False, weights=None, masses=None) -> jax.Array:
        """M a on every dof [n_nodes, d], for the accelerations ``a`` [n_nodes, d] of every dof (the prescribed ones
        included), without a matrix: cell by cell at the points of the full rule (consistent), or the lumped masses
        times ``a`` (``lumped``), the mass of `mass` with the merged values ``params`` (`_params`). On the free rows
        M_ff a_f + M_fp a_p, the coupling of the accelerations of the prescribed dofs (a moving support); on the
        prescribed rows the inertia that their reactions carry; zero on the nodes of no cell. With ``weights`` (one
        value per cell of every block, [n_cells of the block] each), the mass of each cell times its weight (the
        mass term of the damping, `_damping_force`). With ``lumped``, ``masses`` [n_nodes] are those lumped masses
        already computed by the caller (`_lumped` of ``params`` and ``weights``: the transient analysis computes them
        once, out of its time loop), None to compute them here. Differentiable in ``params``, ``a``, ``masses`` and
        the coordinates (`with_nodes`)."""
        if lumped:
            masses = self._lumped(params, weights) if masses is None else masses
            if masses.shape != a.shape:
                raise ValueError(f"the lumped masses have shape {tuple(masses.shape)}, not that of the accelerations "
                                 f"{tuple(a.shape)}: `_lumped` is [n_nodes, dofs_per_node] since task T04.3")
            return masses * a
        out = jnp.zeros_like(a)
        dim = self.dofmap.dimension
        every = weights is None
        weights = [None] * len(self.geometry) if weights is None else weights
        for ref, conn, w, c in zip(self.topology.full_references, self.topology.connectivities, self._densities(params),
                                   weights):
            w = w if c is None else c[:, None] * w
            at_points = jnp.einsum("qb,cbi->cqi", ref.N, a[conn][..., :dim])      # a at the points
            part = jnp.einsum("qa,cq,cqi->cai", ref.N, w, at_points)
            out = out.at[conn].add(part) if dim == a.shape[-1] else out.at[conn, :dim].add(part)
        if every:                                      # the discrete cells: in no damping of a material
            lines = [(b, M_e) for b, M_e in zip(self.topology.discrete, self._discrete_mass(params))
                     if b.material is not None]
            for b, M_e in lines:                       # the trusses, the beams and the shells: M_e a_e
                w = self._width(b)
                a_e = a[b.connectivity][..., :w].reshape(b.cells.shape[0], -1)
                part = jnp.einsum("cij,cj->ci", M_e, a_e).reshape(b.connectivity.shape + (w,))
                out = out.at[b.connectivity, :w].add(part)
            for b in self.topology.discrete:
                if b.formulation == "point_mass":
                    node = b.connectivity[:, 0]
                    m, inertia = self._point_mass(params, b)
                    if dim == a.shape[-1]:
                        out = out.at[node].add(m[:, None] * a[node])
                    else:                              # the translations by the mass, the rotations by the inertias
                        a_node = a[node]
                        out = out.at[node].add(jnp.concatenate([m[:, None] * a_node[:, :dim],
                                                                inertia * a_node[:, dim:]], axis=1))
        return out

    # -- the spins (``Setup.spin``, task T06.1) ---------------------------------------------------------------------
    @property
    def _spins(self) -> bool:
        """Whether cells of the structure spin (``Setup.spin``): it is computed in their rotating frame. Static
        (host)."""
        return bool(self.topology.spins)

    def _spin_frames(self, params) -> list:
        """Per continuous block, ``(speed, Pi, cross, point)`` of each of its cells, [n_cells], [n_cells, d, d] (twice)
        and [n_cells, d]: the angular velocity of its spin, the projection Pi = I - e e^T across the axis e, the
        matrix of e x (zero in axisymmetry, whose model has no hoop dof) and the point of the axis; zero on a cell of
        no spin; None for a block of no spinning cell. In 3D e is ``"<spin>.axis"`` normalized, in plane z (Pi = I, e x
        = [[0, -1], [1, 0]]), in axisymmetry the axis y of the model (Pi = diag(1, 0)) through the origin: its point
        key is None there (``"<spin>.point"`` is held at 0 by the rule ``"zero"`` of its checks)."""
        t = self.topology
        d = t.dofmap.dimension
        axisymmetric = "axisymmetric" in t.hypotheses
        speeds, projections, crosses, points = [], [], [], []
        for _, speed, axis, point in t.spins:
            speeds.append(jnp.asarray(params[speed], jnp.float64))
            points.append(jnp.zeros(d) if point is None else jnp.asarray(params[point], jnp.float64))
            if d == 3:
                e = jnp.asarray(params[axis], jnp.float64)
                e = e / jnp.linalg.norm(e)
                projections.append(jnp.eye(3) - jnp.outer(e, e))
                crosses.append(jnp.cross(e, jnp.eye(3)).T)                    # its column k: e x e_k
            elif axisymmetric:
                projections.append(jnp.diag(jnp.asarray([1.0, 0.0])))
                crosses.append(jnp.zeros((2, 2)))
            else:
                projections.append(jnp.eye(2))
                crosses.append(jnp.asarray([[0.0, -1.0], [1.0, 0.0]]))
        speeds = jnp.stack(speeds + [jnp.zeros(())])                        # the last: the cells of no spin
        projections, crosses = (jnp.stack(a + [jnp.zeros((d, d))]) for a in (projections, crosses))
        points = jnp.stack(points + [jnp.zeros(d)])
        return [None if index is None else (speeds[index], projections[index], crosses[index], points[index])
                for index in t.spin_cells]

    def _spin_density(self, params) -> list:
        """`_densities` of the blocks with spinning cells (a material without rho counts 0 there), None for the
        others."""
        return [None if index is None else density
                for index, density in zip(self.topology.spin_cells, self._densities(params, absent=0.0))]

    def _spin_matrices(self, params, gyroscopic: bool = False) -> list:
        """Per continuous block, the spin softening K_s = speed^2 m (x) Pi of its cells, or with ``gyroscopic`` the
        gyroscopic matrix G = 2 speed m (x) [e x] [n_cells, d n, d n] (node-major, as the element stiffness), m_ab =
        int rho N_a N_b dV the scalar consistent mass of the cell (the full rule, whatever the mass of an analysis:
        M, K_s and G share it); None for a block of no spinning cell."""
        out = []
        for ref, density, frame in zip(self.topology.full_references, self._spin_density(params),
                                       self._spin_frames(params)):
            if frame is None:
                out.append(None)
                continue
            speed, projection, cross, _ = frame
            m = jnp.einsum("qa,cq,qb->cab", ref.N, density, ref.N)
            A = 2.0 * speed[:, None, None] * cross if gyroscopic else (speed ** 2)[:, None, None] * projection
            n, d = m.shape[1], A.shape[-1]
            out.append(jnp.einsum("cab,cik->caibk", m, A).reshape(-1, n * d, n * d))
        return out

    def _spin_force(self, params, field, gyroscopic: bool = False) -> jax.Array:
        """K_s ``field`` (or with ``gyroscopic`` G ``field``) on every dof [n_nodes, dofs_per_node], for the nodal
        ``field`` [n_nodes, dofs_per_node] of every dof (the prescribed ones included), cell by cell without a matrix
        (as `_inertia`): speed^2 Pi sum_b m_ab field_b (or 2 speed e x sum_b m_ab field_b) on the translations of the
        nodes of each spinning cell; zero elsewhere."""
        out = jnp.zeros_like(field)
        dim = self.dofmap.dimension
        for ref, conn, density, frame in zip(self.topology.full_references, self.topology.connectivities,
                                             self._spin_density(params), self._spin_frames(params)):
            if frame is None:
                continue
            speed, projection, cross, _ = frame
            at_points = jnp.einsum("qb,cbi->cqi", ref.N, field[conn][..., :dim])
            part = jnp.einsum("qa,cq,cqi->cai", ref.N, density, at_points)              # sum_b m_ab field_b
            A = 2.0 * speed[:, None, None] * cross if gyroscopic else (speed ** 2)[:, None, None] * projection
            part = jnp.einsum("cik,cak->cai", A, part)
            out = out.at[conn].add(part) if dim == field.shape[-1] else out.at[conn, :dim].add(part)
        return out

    def _spin_energy(self, params, u, k: int, density=None, frame=None) -> jax.Array:
        """The potential of the spin softening of the cells of block ``k`` [n_cells], -1/2 speed^2 int rho |Pi u|^2 dV
        (at the points of the full rule), for the displacements ``u`` [n_nodes, d] (the translations): its Hessian is
        -K_s (`_spin_matrices`), so that `strain_energy` keeps `stiffness` as its Hessian. Quadratic in u (the
        potential of the centrifugal force on the displacements; that on the reference positions is the load f_c,
        `_centrifugal`)."""
        density = self._spin_density(params)[k] if density is None else density
        speed, projection, _, _ = self._spin_frames(params)[k] if frame is None else frame
        ref, conn = self.topology.full_references[k], self.topology.connectivities[k]
        at_points = jnp.einsum("qb,cbi->cqi", ref.N, u[conn])
        across = jnp.einsum("cik,cqk->cqi", projection, at_points)
        return -0.5 * speed ** 2 * jnp.einsum("cq,cqi,cqi->c", density, at_points, across)

    def _centrifugal(self, params) -> jax.Array:
        """f_c on every dof [n_nodes, dofs_per_node]: the centrifugal load of the reference configuration, speed^2 Pi
        sum_b m_ab (X_b - point) = speed^2 Pi int rho N_a (X - point) dV on node a of each spinning cell (X
        interpolated by the shape functions: exact for the isoparametric cells), from the coordinates of their nodes
        (``cell_nodes``: `with_nodes` moves them)."""
        out = jnp.zeros((self.dofmap.n_nodes, self.dofmap.dofs_per_node))
        dim = self.dofmap.dimension
        for ref, conn, density, frame, X in zip(self.topology.full_references, self.topology.connectivities,
                                                self._spin_density(params), self._spin_frames(params),
                                                self.cell_nodes):
            if frame is None:
                continue
            speed, projection, _, point = frame
            at_points = jnp.einsum("qb,cbi->cqi", ref.N, X - point[:, None, :])
            part = jnp.einsum("qa,cq,cqi->cai", ref.N, density, at_points)
            part = jnp.einsum("cik,cak->cai", (speed ** 2)[:, None, None] * projection, part)
            out = out.at[conn].add(part) if dim == out.shape[-1] else out.at[conn, :dim].add(part)
        return out

    def gyroscopic(self, values: dict | None = None) -> SparseMatrix:
        """Return the gyroscopic matrix G on the free dofs: the Coriolis forces of the spinning cells.

        Parameters
        ----------
        values : dict, optional
            Named values (partial), such as ``"disc.speed"``.

        Returns
        -------
        SparseMatrix
            Antisymmetric, on the pattern of K; zero without a spin and in axisymmetry. Enters ``M a + (C + G) v + (K -
            K_s) u = f + f_c``. Differentiable.

        Notes
        -----
        Complex modes: ``modal_analysis(K, M, n, C=C + G, settings=modal_settings(symmetric=False))``. See
        ``docs/guide/model.md#structuregyroscopic``. """
        return self._gyroscopic(self._params(values, "gyroscopic"))

    def _gyroscopic(self, params) -> SparseMatrix:
        """`gyroscopic` at the parameters ``params`` (all the named values)."""
        return self.assembler.assemble(self._zero_filled(self._spin_matrices(params, gyroscopic=True) if self._spins
                                                         else None))

    def _zero_filled(self, matrices) -> list:
        """The element matrices ``matrices`` of the continuous blocks (None for a block without) completed with zeros
        for those blocks and for the discrete ones, the list that `Assembler.assemble` takes (one pattern: K's)."""
        d = self.dofmap.dimension
        out = [jnp.zeros((conn.shape[0], d * conn.shape[1], d * conn.shape[1])) if m is None else m
               for conn, m in zip(self.topology.connectivities, matrices or (None,) * len(self.geometry))]
        sizes = [self._width(b) * b.connectivity.shape[1] for b in self.topology.discrete]
        return out + [jnp.zeros((b.cells.shape[0], size, size)) for b, size in zip(self.topology.discrete, sizes)]

    def _unspun(self, what: str, why: str) -> None:
        """Refuse ``what`` (an analysis, a reduction) of a structure whose cells spin (``Setup.spin``): ``why`` says
        what it does not take of the rotating frame and what to do."""
        if self._spins:
            names = [name for name, *_ in self.topology.spins]
            raise ValueError(f"{what}: the structure spins (the spins {names}, Setup.spin: its rotating frame, task "
                             f"T06.1), and {why}")

    def _gyroscopic_force(self, params, v) -> jax.Array:
        """G v on every dof [n_nodes, dofs_per_node] for the velocities ``v`` of every dof, without a matrix
        (`_spin_force`): the Coriolis forces of the transient analyses; zero without a spin."""
        if not self._spins:
            return jnp.zeros_like(v)
        return self._spin_force(params, v, gyroscopic=True)

    def _width(self, b) -> int:
        """The dofs of each node of the discrete block ``b`` in its element matrices: all those of a node of the model
        for a block with rotational keywords (`elements.discrete.ROTATIONS`), for beams and shells, the translations for
        the others (the pattern of a model with rotations is then that of its solids, plus the rotations of the cells
        that turn)."""
        if b.formulation in _TURNING or any(k in discrete.ROTATIONS for k, _ in b.keys):
            return self.topology.dofmap.dofs_per_node
        return self.topology.dofmap.dimension

    def _line_values(self, params, b, *names) -> list:
        """The values ``names`` of the cells of the block of trusses, beams or shells ``b`` [n_cells] each: those of its
        declaration (``area``, ``inertia_y``... ; None for a shear factor not given) and of its material (``E``,
        ``nu``, ``rho``: a material without rho is refused, as by `_per_cell`)."""
        keys = dict(b.keys)
        out = []
        for name in names:
            if name in materials._parameters(materials.isotropic_elastic) or name == "rho":
                key = f"{b.material}.{name}"
                if key not in params:
                    raise ValueError(f"the materials [{b.material!r}] have no {name} (setup.material(name, ..., "
                                     f"{name}=...))")
                out.append(_values.take(params[key], b.cells))
            else:
                out.append(_values.take(params[keys[name]], b.cells) if name in keys else None)
        return out

    def _beam_local(self, params, b, x) -> tuple:
        """``(K_l, R)`` of the cells of the block of beams ``b`` of node coordinates ``x`` [n_cells, 2, 3]: their local
        stiffness [n_cells, 12, 12] (`elements.beam.beam_stiffness`) and their frame [n_cells, 3, 3], computed from
        the orientation of the declaration (a vector [3])."""
        E, nu, A, Iy, Iz, J, ky, kz = self._line_values(params, b, "E", "nu", "area", "inertia_y", "inertia_z",
                                                          "torsion", "shear_y", "shear_z")
        return _beams_local(x, params[dict(b.keys)["orientation"]], E, nu, A, Iy, Iz, J, ky, kz)

    def _discrete_stiffness(self, params) -> list:
        """The element stiffness of every discrete block, [n_cells, k w, k w] (``w`` of `_width`): a spring's
        (`elements.discrete`, its coordinates from ``discrete_nodes``, ``axial`` and the stiffnesses along
        the axes from the named values of its declaration), zero for a point mass (one pattern for K and M), that of a
        truss, a beam or a shell in the global axes (`elements.beam`, `elements.shell`, from the values of its
        declaration and its material)."""
        dim = self.topology.dofmap.dimension
        out = []
        for b, x in zip(self.topology.discrete, self.discrete_nodes):
            d = self._width(b)
            if b.formulation == "point_mass":
                out.append(jnp.zeros((b.cells.shape[0], d, d)))
                continue
            if b.formulation == "truss":
                E, A = self._line_values(params, b, "E", "area")
                out.append(_trusses_stiffness(x, E, A))
                continue
            if b.formulation == "beam":
                out.append(_beams_global(*self._beam_local(params, b, x)))
                continue
            if b.formulation == "shell":
                out.append(_shells_stiffness(x, *self._line_values(params, b, "E", "nu", "thickness", "drilling")))
                continue
            keys = dict(b.keys)
            axial = _values.take(params[keys["axial"]], b.cells) if "axial" in keys else None
            axes = [c for c in _COMPONENTS[:dim]]
            components = jnp.stack([_values.take(params[keys[c]], b.cells) if c in keys else jnp.zeros(b.cells.shape)
                                    for c in axes], axis=-1) if any(c in keys for c in axes) else None
            if d == dim:
                out.append(jax.vmap(discrete.spring_matrix)(x, axial, components))
                continue                                            # with rotations, the six dofs of each node
            turns = jnp.stack([_values.take(params[keys[c]], b.cells) if c in keys else jnp.zeros(b.cells.shape)
                               for c in _COMPONENTS[3:]], axis=-1)
            out.append(jax.vmap(discrete.spring_matrix)(x, axial, components, turns))
        return out

    def _discrete_mass(self, params, lumped: bool = False) -> list:
        """The element mass of every discrete block, [n_cells, k w, k w] (``w`` of `_width`): m I on the node of a
        point mass (the same consistent and lumped), zero for a spring, the mass of a truss, a beam or a shell in the
        global axes (`elements.beam`, `elements.shell`), consistent or with ``lumped`` diagonal (the lumped mass of the
        relations, `_lumped_mass`)."""
        out = []
        for b, x in zip(self.topology.discrete, self.discrete_nodes):
            d = self._width(b)
            if b.formulation == "truss":
                rho, A = self._line_values(params, b, "rho", "area")
                out.append(_trusses_mass(x, rho, A, lumped))
                continue
            if b.formulation == "beam":
                values = self._line_values(params, b, "E", "nu", "rho", "area", "inertia_y", "inertia_z", "shear_y",
                                           "shear_z")
                out.append(_beams_mass(x, params[dict(b.keys)["orientation"]], *values, lumped))
                continue
            if b.formulation == "shell":
                mass = _shells_mass(x, *self._line_values(params, b, "rho", "thickness", "drilling"), lumped)
                out.append(jax.vmap(jnp.diag)(mass.reshape(mass.shape[0], -1)) if lumped else mass)
                continue
            if b.formulation == "point_mass":
                m, inertia = self._point_mass(params, b)
                if d == self.topology.dofmap.dimension:
                    out.append(m[:, None, None] * jnp.eye(d))
                else:                                              # diag(m, m, m, I_x, I_y, I_z), per cell
                    out.append(jax.vmap(lambda m, i: jnp.diag(jnp.concatenate([jnp.full(d - 3, m), i])))(m, inertia))
            else:
                size = b.connectivity.shape[1] * d
                out.append(jnp.zeros((b.cells.shape[0], size, size)))
        return out

    def _discrete_energy(self, params, u):
        """The energy 1/2 u_e^T K_e u_e of the springs, the trusses, the beams and the shells, on the displacements
        ``u`` [n_nodes, d] of every dof."""
        total = 0.0
        for b, K_e in zip(self.topology.discrete, self._discrete_stiffness(params)):
            if b.formulation != "point_mass":
                u_e = u[b.connectivity][..., :self._width(b)].reshape(b.cells.shape[0], -1)
                total = total + 0.5 * jnp.einsum("ci,cij,cj->", u_e, K_e, u_e)
        return total

    def _discrete_rows(self, params, z):
        """The sums over the cells of |K_e| z_e of the springs, scattered on the nodes [n_nodes, d] for a field ``z``
        [n_nodes, d] (``|K_e|`` the absolute values of the entries): Gershgorin's row sums of the springs, for
        Weyl's term of the stable step (`analysis._explicit`)."""
        rows = jnp.zeros_like(z)
        for b, K_e in zip(self.topology.discrete, self._discrete_stiffness(params)):
            if b.formulation == "spring":
                w = self._width(b)
                z_e = z[b.connectivity][..., :w].reshape(b.cells.shape[0], -1)
                r = jnp.einsum("cij,cj->ci", jnp.abs(K_e), z_e).reshape(b.connectivity.shape + (w,))
                rows = rows.at[b.connectivity, :w].add(r)
        return rows

    def _rayleigh(self, params):
        """(alpha, beta) of what the cells can have, two arrays [r]: the dampings of each slot of the cells
        (``topology.damping_slots``: the ``damping_mass`` and the ``damping_stiffness`` of the material that a cell
        has) plus that of the structure, and the damping of the structure alone (the cells of no damped material, the
        springs); None without a damping declaration. The stable step of central differences takes the largest
        damping ratio among them."""
        t = self.topology
        if t.damping is None:
            return None
        out = []
        for keyword in ("mass", "stiffness"):
            terms = self._slot_values(params, keyword)
            g = self._global_value(params, keyword)
            if g is not None:
                terms = [_plus(x, g) for x in terms] + [g]
            out.append(jnp.stack(terms))
        return tuple(out)

    def _global_value(self, params, keyword: str):
        """The ``mass`` or ``stiffness`` of the damping of the structure (``"damping.<keyword>"``), None without it."""
        name = self.topology.damping_global
        return None if name is None else jnp.asarray(params[f"{name}.{keyword}"])

    def _slot_values(self, params, keyword: str) -> list:
        """The ``mass`` or ``stiffness`` of each slot of ``topology.damping_slots``, a list of numbers (the sum of the
        ``damping_mass`` or the ``damping_stiffness`` of the materials that add there, not that of the structure; a
        material has the one that is given only), each as the values ``params`` hold (a traced one stays traced
        alone)."""
        t = self.topology

        def term(name):
            key = f"{name}.damping_{keyword}"
            return jnp.asarray(params[key]) if key in params else jnp.zeros(())

        return [functools.reduce(_plus, (term(t.damping[i]) for i in slot)) for slot in t.damping_slots]

    def _cell_rayleigh(self, params):
        """(alpha, beta) of the dampings of the materials (not that of the structure, `_global_rayleigh`): the
        two numbers of the one damping that takes every cell (``topology.damping_cells`` None), or one value per cell
        of every block each ([n_cells of the block], 0 on a cell of none); None without such a damping."""
        t = self.topology
        if not t.damping_slots:
            return None
        values = [self._slot_values(params, keyword) for keyword in ("mass", "stiffness")]
        if t.damping_cells is None:
            return values[0][0], values[1][0]                           # one slot: its two numbers
        return tuple(self._blocks(jnp.concatenate([jnp.stack(v), jnp.zeros(1)])[t.damping_cells])
                     for v in values)                                   # -1: the zero appended

    def _global_rayleigh(self, params):
        """(alpha, beta) of the damping of the structure, on every cell, the springs and the point masses included;
        None without it."""
        if self.topology.damping_global is None:
            return None
        return self._global_value(params, "mass"), self._global_value(params, "stiffness")

    def _ratio_key(self) -> str | None:
        """``"damping.ratio"``, the modal damping ratio of the damping of the structure (``Setup.damping(...,
        ratio=)``), None without it."""
        return next((f"{d.name}.ratio" for d in (self.topology.declarations or {}).values()
                     if d.kind == "damping" and "ratio" in d.values), None)

    def _modal_ratio(self, params):
        """zeta, the modal damping ratio of the modes (``Setup.damping(..., ratio=)``, a number, 0 when not given)
        from the merged values ``params``; None without the damping of the structure. The damping of the
        modes of an analysis that takes them, C_r = Phi^T C Phi + diag(2 zeta omega) (task T02.7); not in `_damping`
        nor `_damping_force`, which are matrices of cells."""
        key = self._ratio_key()
        return None if key is None else params[key]

    def _unmodal(self, params, what: str, remedy: str):
        """``params`` (the merged values), checked to hold no modal damping ratio that is not zero (`_modal_ratio`)
        for the analysis ``what``, which does not take the modes; ``remedy`` says what to take instead. A ratio known
        here raises ValueError; one traced (``jax.jit``, ``jax.vmap``, ``jax.grad`` over it, or over every value) is
        checked when the computation runs (``equinox.error_if`` on ``params``: the analysis raises if a case has one),
        so that a zero ratio among traced values passes."""
        key = self._ratio_key()
        if key is None:
            return params
        value = params[key]
        message = (f"{what}: the damping {key.split('.')[0]!r} has a modal damping ratio ({key} = {{}}): a modal "
                   f"damping ratio is a damping of the modes, which {what} does not take; {remedy}")
        if isinstance(value, jax.core.Tracer):
            return eqx.error_if(params, jnp.any(value != 0.0), message.format("not zero"))
        if np.any(np.asarray(value) != 0.0):
            raise ValueError(message.format(f"{np.asarray(value).ravel()[0]:g}"))
        return params

    def _damping(self, params, *, lumped: bool = False, stiffness=None):
        """C = sum over the cells of (alpha_c M_c + beta_c K_c) on the free dofs (`SparseMatrix`, the pattern of K),
        M_c consistent or ``lumped`` (that of `mass`): the damping of the structure, alpha M + beta K on every cell (the
        springs and the point masses included), plus that of the materials, alpha_c and beta_c those
        of each cell (`_cell_rayleigh`; the discrete cells are in none of them). Each part: with the consistent mass one
        assembly of the element matrices alpha_c M_e + beta_c K_e, with the lumped one the assembly of the beta_c K_e
        and the diagonal of the lumped masses of the cells times their alpha_c (`_lumped_mass`). None without a
        damping declaration. ``stiffness``: the element stiffness of every block when the caller has it
        (`_element_stiffness`), else computed; with a spin (``Setup.spin``) the elastic one is computed here whatever
        the caller has, beta K without the spin softening K_s (task T06.1)."""
        by_region, whole = self._cell_rayleigh(params), self._global_rayleigh(params)
        if by_region is None and whole is None:
            return None
        if stiffness is None or self._spins:            # a spin: the elastic K, without its softening (T06.1)
            stiffness = self._element_stiffness(params, spun=False)
        parts = []
        if whole is not None:                                                   # one damping on every cell
            alpha, beta = whole
            parts.append(self._damping_matrix(params, alpha, beta, True, lumped, stiffness))
        if by_region is not None:
            alpha, beta = by_region
            parts.append(self._damping_matrix(params, alpha, beta, self.topology.damping_cells is None, lumped,
                                              stiffness))
        return functools.reduce(operator.add, parts)

    def _damping_matrix(self, params, alpha, beta, every: bool, lumped: bool, stiffness):
        """alpha M + beta K with two numbers (``every``: every cell, the discrete ones included), or with one value per
        cell of every continuous block (the discrete cells zero): `_damping`."""
        if every:
            if lumped:
                return self._lumped_mass(params) * alpha + self.assembler.assemble(stiffness) * beta
            return self.assembler.assemble([alpha * m + beta * k for m, k in zip(self._element_mass(params),
                                                                                   stiffness)])
        n = len(beta)                                   # the discrete cells are in no damping of a material: zero
        if lumped:
            return self._lumped_mass(params, alpha) + self.assembler.assemble(
                [b[:, None, None] * k for b, k in zip(beta, stiffness)] + [jnp.zeros_like(k) for k in stiffness[n:]])
        return self.assembler.assemble([a[:, None, None] * m + b[:, None, None] * k
                                        for a, b, m, k in zip(alpha, beta, self._element_mass(params), stiffness)]
                                       + [jnp.zeros_like(k) for k in stiffness[n:]])

    def _damping_force(self, params, v, *, lumped: bool = False, masses=None, cells=None, plain=None) -> jax.Array:
        """C v on every dof [n_nodes, d] for the velocities ``v`` [n_nodes, d] of every dof, without a matrix (the C of
        `_damping`, its prescribed rows and columns included): the inertia of ``v`` with the mass of each cell times its
        alpha_c (`_inertia`, consistent or ``lumped``) plus the internal forces of ``v`` with those of each cell times
        its beta_c (`_internal_force` with the cell matrices ``cells``: beta_c K_c v); the damping of the structure on
        every cell, alpha M v + beta K v (the elastic K of the cells of a spin, without K_s: ``spun=False``), added to
        that of the materials. With ``lumped``, ``masses`` [n_nodes] are the lumped masses of the mass term of the
        materials already computed by the caller (`_inertia`: `_lumped` of ``params`` with one damping on every cell,
        weighed by the alpha_c of the cells (``_lumped(params, alpha_c)``) with the dampings of the materials),
        ``plain`` those of every cell unweighted (that of the structure's term); None to compute them here. Zero without
        a damping declaration. Differentiable in ``params``, ``v``, ``masses`` and the coordinates."""
        by_region, whole = self._cell_rayleigh(params), self._global_rayleigh(params)
        if by_region is None and whole is None:
            return jnp.zeros_like(v)
        out = jnp.zeros_like(v)
        if whole is not None:
            alpha, beta = whole
            if plain is None and (by_region is None or self.topology.damping_cells is None):
                plain = masses                           # not weighed by materials: the ``masses`` are the plain ones
            out = out + alpha * self._inertia(params, v, lumped=lumped, masses=plain if lumped else None) + \
                beta * self._internal_force(params, v, cells, spun=False)
        if by_region is not None:
            alpha, beta = by_region
            if self.topology.damping_cells is None:                             # one damping on every cell
                out = out + alpha * self._inertia(params, v, lumped=lumped, masses=masses) + \
                    beta * self._internal_force(params, v, cells, spun=False)
            else:
                out = out + self._inertia(params, v, lumped=lumped, weights=alpha, masses=masses) + \
                    self._internal_force(params, v, cells, beta, spun=False)
        return out

    def _velocity(self, params) -> jax.Array:
        """v_0 [n_nodes, d]: the initial velocities of the declarations (`Setup.initial_velocity`) on the free dofs
        that they give (the first declaration of a dof holds it), zero elsewhere: the dofs that none gives, the
        prescribed ones (they move as their displacements impose) and those of the nodes of no cell; on the slaves of
        the relations T_S v_F (they follow their masters). In a frame, the sum of the components along its axes;
        beside a displacement in a frame, the closest motion that the relations admit (`_free`)."""
        t = self.topology
        shape = (t.dofmap.n_nodes, t.dofmap.dofs_per_node)
        if not t.velocities:
            return jnp.zeros(shape)
        values = [_values.take(params[key], nodes) for key, nodes in t.velocities]
        if t.velocity_weights is None:
            v = jnp.zeros(t.dofmap.n_dofs).at[t.velocity_dofs].set(jnp.concatenate(values)).reshape(shape)
        else:                                                            # sum_c v_c' e_c'
            v = jnp.zeros(t.dofmap.n_dofs).at[t.velocity_dofs].add(_weighted(values, t.velocity_weights))
            v = v.reshape(shape)
        if t.dofmap._relations is not None:                              # the slaves follow their masters: T_S v_F
            v = t.dofmap.expand(self._free(v))
        return v

    def _tangential(self, field):
        """The nodal ``field`` [n_nodes, d] with, at each node that a displacement holds in a frame, its projection on
        the admissible motions of the node (``topology.tangents``; `model._frames`): what its free dofs give through
        `assembly.DofMap.expand` then depends on no choice of the slaves."""
        if self.topology.tangents is None:
            return field
        dofs, P = self.topology.tangents
        flat = jnp.reshape(jnp.asarray(field), (-1,))
        return flat.at[dofs].set(jnp.einsum("nij,nj->ni", P, flat[dofs])).reshape(jnp.shape(field))

    def _imposed(self, params):
        """The values [n_nodes, d] that the displacements of the declarations impose, for the viewer: u_0 (`_lifting`),
        at a node held in a frame its part along the directions held (u_0 has the whole value on the slaves)."""
        lifted = self._lifting(params)
        if self.topology.tangents is None:
            return lifted
        dofs, P = self.topology.tangents
        flat = lifted.reshape(-1)
        return flat.at[dofs].add(-jnp.einsum("nij,nj->ni", P, flat[dofs])).reshape(lifted.shape)

    def _admissible(self, field, imposed):
        """The nodal ``field`` [n_nodes, d] (a displacement or a velocity given) as the linear relations take it, T q +
        ``imposed`` (the lifting, or its rate): q its free dofs (`_free`), the slaves following their masters."""
        return self.dofmap.expand(self._free(field, imposed)) + imposed

    def _free(self, field, imposed=0.0):
        """The free dofs q [n_free] of a nodal ``field`` [n_nodes, d] given beside the ``imposed`` part (`_admissible`):
        its entries there; with a displacement in a frame, those of the motion that the relations admit the closest to
        field - imposed: node by node (`_tangential`) when these supports are the only relations, else of all the
        relations together, in the weights of `model._frames.settling` (T^T W T q = T^T W field, by conjugate
        gradients, 2 to 77 iterations measured; an error raised when the computation runs if they do not converge)."""
        t, dofmap = self.topology, self.dofmap
        if t.tangents is None:
            return dofmap.restrict(field)
        field = field - imposed
        start = dofmap.restrict(self._tangential(field))
        if t.settling is None:
            return start
        weights, scale = t.settling

        def normal(q):
            return dofmap._project(weights * dofmap.expand(q))

        given = dofmap._project(weights * field)
        size = jax.lax.stop_gradient(jnp.maximum(jnp.linalg.norm(given), jnp.linalg.norm(weights * field)))
        q = cg(normal, given, x0=jax.lax.stop_gradient(start), tol=0.0, atol=_SETTLED * size, maxiter=_SETTLING,
               M=lambda r: scale * r)[0]
        return eqx.error_if(q, ~(jnp.linalg.norm(given - normal(q)) <= _UNSETTLED * size), _NOT_SETTLED)

    def _energy(self, params, u, weights=None, blocks=None, spun: bool = True):
        """W(params, u) (`strain_energy`); with ``weights`` (one value per cell of every block, [n_cells of the
        block] each), the sum of the energies of the cells times their weights (the stiffness term of the damping,
        `_damping_force`); with ``blocks`` (a bool per block, None: all), the energy of those blocks alone (the
        blocks without cell matrices of `_internal_force`). The cells of a spin (``Setup.spin``, task T06.1) add the
        potential of their softening (``_spin_energy``), but with ``spun`` False: the elastic energy alone (the
        stiffness term of Rayleigh's damping, `_damping_force`)."""
        t = self.topology
        n = len(self.geometry)
        full = u                                           # (the springs take the rotations too)
        if self.dofmap.dofs_per_node != self.dofmap.dimension:
            u = u[:, :self.dofmap.dimension]               # the continuous cells: the translations
        springs = weights is None and blocks is None       # the springs: in no damping of a material, no block chosen
        weights = [None] * n if weights is None else weights
        blocks = (True,) * n if blocks is None else blocks
        laws = list(zip(t.densities, self._law_values(params)))
        parts = zip(t.connectivities, self.geometry, self._weights(params), laws, self._hoops(), self._means(),
                    weights, blocks, self._frames(params))
        total = sum(_weighed(jax.vmap(partial(_cell_energy, density=density))(
                        dN_dx, dV, u[conn], parameters, hoop, mean, R), w)
                    for conn, (dN_dx, _), dV, (density, parameters), hoop, mean, w, wanted, R in parts
                    if wanted)
        if self._spins and spun:                           # the potential of the spin softening (task T06.1)
            for k, (density, frame) in enumerate(zip(self._spin_density(params), self._spin_frames(params))):
                if frame is not None and blocks[k]:
                    total = total + _weighed(self._spin_energy(params, u, k, density, frame), weights[k])
        return total + self._discrete_energy(params, full) if springs and t.discrete else total

    def _lifting(self, params):
        """u_0 [n_nodes, d]: the values of the displacements on the dofs they hold, zero elsewhere; with linear
        relations, on their slaves B_S u_P + V_S v (u_P those values, v the second members ``"<name>.value"`` read at
        the node of the slave of each equation): u = T q + u_0. Linear in the values."""
        t = self.topology
        shape = (t.dofmap.n_nodes, t.dofmap.dofs_per_node)
        if not t.lifted:
            return jnp.zeros(shape)
        if t.dofmap._relations is None:
            values = jnp.concatenate([_values.take(params[key], nodes) for key, nodes in t.lifting])
            return jnp.zeros(t.dofmap.n_dofs).at[t.lifting_dofs].set(values).reshape(shape)
        u = jnp.zeros(t.dofmap.n_dofs)
        if t.lifting:
            values = jnp.concatenate([_values.take(params[key], nodes) for key, nodes in t.lifting])
            u = u.at[t.lifting_dofs].set(values)
        r = t.dofmap._relations
        slaves = jnp.zeros(r.size).at[r.held_rows].add(r.held_vals * u[r.held_cols])
        if any(key is not None for key, _ in t.relation_values):
            v = jnp.concatenate([jnp.zeros(nodes.size) if key is None else _values.take(params[key], nodes)
                                 for key, nodes in t.relation_values])
            slaves = slaves.at[r.value_rows].add(r.value_vals * v[r.value_cols])
        return u.at[r.slaves].set(slaves).reshape(shape)

    def _reactions(self, r):
        """The reactions [n_nodes, d] of the residual ``r`` [n_nodes, d] on every dof (the internal and contact forces,
        and the inertia, minus the external ones): on the prescribed dofs r_P plus, with linear relations, the
        forces that their slaves bring them, B_S^T r_S (`assembly.DofMap._reacted`); zero elsewhere. At a node
        that a displacement holds in a frame (``Setup.frame``), the force of all its supports in global components: the
        part of r along the directions that they hold, (I - P) r (``topology.tangents``), as r_P is the part of r on the
        prescribed dofs (at an equilibrium the rest is zero; in time it is not, M a + F being balanced within a step),
        r with the forces C^T lambda that the other relations bring to the node (``topology.frame_ties``)."""
        prescribed = jnp.asarray(self.topology.prescribed.reshape(self.dofmap.n_nodes, -1))
        out = jnp.where(prescribed, self.dofmap._reacted(r), 0.0)
        if self.topology.tangents is None:
            return out
        dofs, P = self.topology.tangents
        at_nodes = jnp.reshape(jnp.asarray(r), (-1,))[dofs]                                             # [n, d]
        if self.topology.frame_ties is not None:
            entries, equations, coefficients = self.topology.frame_ties
            brought = coefficients * self._relation_forces(r)[equations]
            at_nodes = at_nodes.reshape(-1).at[entries].add(brought).reshape(at_nodes.shape)
        held = at_nodes - jnp.einsum("nij,nj->ni", P, at_nodes)
        return out.reshape(-1).at[dofs].set(held).reshape(out.shape)

    def _relation_forces(self, r):
        """The force of each equation of the linear relations lambda [m] (in the order of the declarations, then of
        the nodes of each) at an equilibrium of residual ``r`` [n_nodes, d] on every dof: r_S + C_S^T lambda = 0
        (`assembly.DofMap._relation_forces`). Private: the force of a tie (task T05.5), what the relations bring to a
        support in a frame (`_reactions`)."""
        return self.dofmap._relation_forces(r)

    def _external(self, params):
        """The external forces on every dof [n_nodes, d]: the forces of the declarations (a total one split equally
        over its nodes), the pressures and the gravity (`load`)."""
        t = self.topology
        shape = (t.dofmap.n_nodes, t.dofmap.dofs_per_node)
        external = jnp.zeros(shape)
        if t.forces:
            pieces = [_values.take(params[key], nodes) if count is None else
                      jnp.broadcast_to(jnp.asarray(params[key]) / count, nodes.shape) for key, nodes, count in t.forces]
            total = jnp.concatenate(pieces) if t.force_weights is None else _weighted(pieces, t.force_weights)
            external = jnp.zeros(t.dofmap.n_dofs).at[t.force_dofs].add(total).reshape(shape)
        if self._spins:                                    # the centrifugal load of the reference (task T06.1)
            external = external + self._centrifugal(params)
        if not (t.pressures or t.gravities):
            return external
        thickness = self._cell_thickness(params)
        areas, volumes = self.load_geometry
        for (key, _, nodes, cells), A in zip(t.pressures, areas):
            p = _values.take(params[key], cells)                                   # the value of the cell of each
            p = p if thickness is None else p * thickness[cells]
            external = _added(external, nodes, -p[:, None, None] * A)
        if t.gravities:
            g = jnp.zeros((t.n_cells, t.dofmap.dimension))                         # the acceleration of each cell
            for key, cells, component in t.gravities:
                g = g.at[cells, component].add(_values.take(params[key], cells))
            density = self._per_cell(params, "rho", absent=0.0)       # the cells of a gravity have one (Setup)
            density = density if thickness is None else density * thickness
            body = self._blocks(density[:, None] * g)                              # rho t g, per block
            for conn, V, b in zip(t.connectivities, volumes, body):
                external = _added(external, conn, V[..., None] * b[:, None, :])
            for b, x in zip(t.discrete, self.discrete_nodes):                     # a point mass: m g
                if b.formulation == "point_mass":
                    if "mass" in dict(b.keys):
                        external = _added(external, b.connectivity[:, 0],
                                          _values.take(params[dict(b.keys)["mass"]], b.cells)[:, None] * g[b.cells])
                elif b.formulation in beam.CELLS:                      # a truss, a beam: rho A L g / 2 on each node
                    A, = self._line_values(params, b, "area")
                    half = density[b.cells] * A * _lengths(x) / 2.0
                    external = _added(external, b.connectivity, half[:, None, None] * g[b.cells][:, None, :])
                elif b.formulation == "shell":                         # rho t g int N_a dA
                    t_e, = self._line_values(params, b, "thickness")
                    shares = (density[b.cells] * t_e)[:, None] * _shells_areas(x)
                    external = _added(external, b.connectivity, shares[..., None] * g[b.cells][:, None, :])
        return external

    def _load(self, params):
        """f [n_free] (`load`): the external forces minus the internal forces of the lifting (`_internal_force`: one
        evaluation, by the gradient of the energy), on the free dofs (T^T of them with linear relations)."""
        f = self._external(params)
        if self.topology.lifted:
            f = f - self._internal_force(params, self._lifting(params))
        return self.dofmap._project(f)

    def _displacements(self, u):
        """``u`` as an array, checked to be the nodal displacements [n_nodes, d] of this structure."""
        u = jnp.asarray(u)
        expected = (self.dofmap.n_nodes, self.dofmap.dofs_per_node)
        if u.shape != expected:
            raise ValueError(f"u must be the nodal displacements {list(expected)}, got shape {list(u.shape)} "
                             "(several fields: jax.vmap over them)")
        return u


def _added(field, nodes, values):
    """``field`` [n_nodes, d] with ``values`` [..., dim] added on ``nodes``: on the translations, the first ``dim``
    components of a node with rotations (the loads of the cells have no moment), all of them without."""
    if values.shape[-1] == field.shape[-1]:
        return field.at[nodes].add(values)
    return field.at[nodes, :values.shape[-1]].add(values)


def _amplitudes(declaration) -> tuple:
    """The keywords of the values of a declaration but its phase (`_PHASE`): the components ``x``, ``y``, ``z`` of a
    displacement, a force, a gravity or an initial velocity, the ``p`` of a pressure; every keyword of another
    declaration."""
    return tuple(keyword for keyword in declaration.values if keyword != _PHASE)


def _cell_products(K, u_e):
    """K_e u_e of every cell [n_cells, m], the cell matrices ``K`` [m, m, n_cells] (the cells last,
    `Structure._cell_matrices`) and the displacements of the cells ``u_e`` [n_cells, m]: the product and the sum over
    the dofs of the cell on the CPU, an einsum elsewhere (the faster writing of each, measured on a hex8 beam: on the
    CPU the einsum of this layout is 2 to 5 times slower, on the GPU the product and sum 1.25 to 1.3 times). Chosen by
    ``jax.lax.platform_dependent``, for the platform the program is lowered for: inside the jit of an analysis the
    arrays are tracers, which carry no device (`linalg._devices.platform` would give the default one)."""
    return jax.lax.platform_dependent(K, u_e, cpu=lambda K, u_e: jnp.sum(K * u_e.T[None], axis=1).T,
                                      default=lambda K, u_e: jnp.einsum("ijc,cj->ci", K, u_e))


def _with_discrete(values, topology, materials: bool = False):
    """``values`` [n, ...] of the cells of the continuous blocks, followed by zeros for the discrete cells (last in the
    order of ``inverse``); with ``materials``, ``values`` of the cells of the materials (the trusses, beams and shells
    among them), followed by zeros for the cells of no material, the springs and the point masses (last in the order of
    ``material_inverse``)."""
    if not topology.discrete:
        return values
    count = sum(b.cells.shape[0] for b in topology.discrete if not materials or b.material is None)
    return jnp.concatenate([values, jnp.zeros((count,) + values.shape[1:], values.dtype)])


def _cell_energy(dN_dx, dV, u_e, parameters, hoop, mean, frame=None, *, density):
    return solid.strain_energy(dN_dx, dV, u_e, *parameters, density=density, hoop=hoop, mean=mean, frame=frame)


# ------------------------------------------------------------------------------------------- trusses and beams
# Their kernels over a block, compiled once per shape (as `stress._points`): run op by op under ``vmap``, the beam
# dispatched some 400 operations per block at each call (85 ms a block of a few thousand cells, task T04.6). Inside a
# caller's ``jit``, ``vmap`` or ``grad`` they are traced inline; the caches hold neither a structure nor its values.
@jax.jit
def _lengths(x):
    """The lengths [n_cells] of the two-node cells of node coordinates ``x`` [n_cells, 2, 3]."""
    return jax.vmap(beam.frame)(x)[1]


@jax.jit
def _beams_local(x, orientation, E, nu, A, Iy, Iz, J, ky, kz):
    """``(K_l, R)`` of a block of beams: their local stiffness [n_cells, 12, 12] and frame [n_cells, 3, 3]."""
    R, L = jax.vmap(beam.frame, in_axes=(0, None))(x, orientation)
    return jax.vmap(beam.beam_stiffness)(L, E, E / (2.0 * (1.0 + nu)), A, Iy, Iz, J, ky, kz), R


#: K_g = T^T K_l T of a block of beams, [n_cells, 12, 12].
_beams_global = jax.jit(jax.vmap(beam.to_global))
#: The stiffness of a block of trusses in the global axes, [n_cells, 2 d, 2 d].
_trusses_stiffness = jax.jit(jax.vmap(beam.truss_stiffness))


@partial(jax.jit, static_argnames="lumped")
def _trusses_mass(x, rho, A, lumped):
    """The mass of a block of trusses, [n_cells, 2 d, 2 d], consistent or ``lumped`` (diagonal)."""
    return jax.vmap(partial(beam.truss_mass, lumped=lumped))(x, rho, A)


@partial(jax.jit, static_argnames="lumped")
def _beams_mass(x, orientation, E, nu, rho, A, Iy, Iz, ky, kz, lumped):
    """The mass of a block of beams in the global axes, [n_cells, 12, 12], consistent or ``lumped`` (diagonal)."""
    R, L = jax.vmap(beam.frame, in_axes=(0, None))(x, orientation)
    if lumped:
        return jax.vmap(jnp.diag)(jax.vmap(beam.lumped_mass)(R, L, rho, A, Iy, Iz))
    local = jax.vmap(beam.beam_mass)(L, E, E / (2.0 * (1.0 + nu)), rho, A, Iy, Iz, ky, kz)
    return jax.vmap(beam.to_global)(local, R)


@jax.jit
def _beams_lumped(x, orientation, rho, A, Iy, Iz):
    """The diagonal of the lumped mass of a block of beams, [n_cells, 2 nodes, 6]."""
    R, L = jax.vmap(beam.frame, in_axes=(0, None))(x, orientation)
    return jax.vmap(beam.lumped_mass)(R, L, rho, A, Iy, Iz).reshape(-1, 2, 6)


# --------------------------------------------------------------------------------------------------------- shells
# As the trusses and beams above (task T04.4); the stiffness by chunks of cells, as `solid._stiffness_matrices`.
@jax.jit
def _shells_stiffness(x, E, nu, thickness, drilling):
    """The stiffness of a block of shells in the global axes, [n_cells, 6 n, 6 n] (`elements.shell`)."""
    cell = lambda a: shell.stiffness_matrix(a[0], *shell.tangents(a[1], a[2]), a[3], a[4])
    return jax.lax.map(cell, (x, E, nu, thickness, drilling), batch_size=min(16384, x.shape[0]))


@partial(jax.jit, static_argnums=4)
def _shells_mass(x, rho, thickness, drilling, lumped):
    """The mass of a block of shells in the global axes, [n_cells, 6 n, 6 n], or with ``lumped`` its diagonal [n_cells,
    n, 6]."""
    mass = jax.vmap(partial(shell.mass_matrix, lumped=lumped))(x, rho, thickness, drilling)
    return mass.reshape(x.shape[0], x.shape[1], 6) if lumped else mass


#: int N_a dA of every node of a block of shells, [n_cells, n].
_shells_areas = jax.jit(jax.vmap(shell.nodal_areas))


def _weighted(pieces: list, weights: tuple):
    """The ``pieces`` of a load (one array per entry of ``topology.forces`` or ``velocities``) concatenated, each times
    its weights (the global component of a direction of its frame; None: 1)."""
    return jnp.concatenate([piece if w is None else piece * w for piece, w in zip(pieces, weights)])


def _weighed(energies, weights):
    """The sum of the energies of the cells of a block [n_cells], each times its weight (None: the sum)."""
    return jnp.sum(energies) if weights is None else jnp.sum(weights * energies)


# ------------------------------------------------------------------------------------------- Setup.build
def _build(mesh: Mesh, tree, declarations: dict, checked, laws: dict, places: dict, dim: int = 3) -> Structure:
    """The structure of the declarations of a ``Setup`` (``Setup.build``), after the checks of the whole model
    (``checked``: `Setup._checked`); ``laws`` {material: energy density}, ``places`` {named value: its place};
    ``dim`` the dimension of the model (`Setup`: 2 for planar cells alone, 3 otherwise, its planar cells shells)."""
    began = time.perf_counter()
    types = list(mesh.cells)
    references = {cell_type: _reference(cell_type) for cell_type in types
                  if cell_type not in discrete.TYPES and cell_type not in beam.TYPES
                  and not (dim == 3 and cell_type in shell.TYPES)}
    _check_jacobians(mesh, list(references.values()), [mesh.cells[t] for t in references], dim)
    starts = np.cumsum([0] + [conn.shape[0] for conn in mesh.cells.values()])

    # the blocks: the cells of one elements declaration (then the solid default), one law and one type; the discrete
    # cells (springs, point masses) in blocks of their own, without a reference element nor a material; the trusses,
    # the beams and the shells too, one block per declaration, material and type, the shells first among them
    blocks, springs, shells = [], [], []
    for group in checked.groups:
        cells = group.cells
        if group.formulation in beam.CELLS or group.formulation == "shell":
            keys = tuple((kw, f"{group.name}.{kw}") for kw in group.values)
            for m in np.unique(checked.material[cells]):
                of_material = cells[checked.material[cells] == m]
                for k, cell_type in enumerate(types):
                    mine = of_material[(of_material >= starts[k]) & (of_material < starts[k + 1])]
                    if mine.size:
                        (shells if group.formulation == "shell" else springs).append(
                            _Discrete(group.formulation, cell_type, mine, mesh.cells[cell_type][mine - starts[k]], keys,
                                      checked.materials[m]))
            if group.formulation == "shell":
                _check_shells(mesh, group.name, [b for b in shells if b.keys == keys])
            continue
        if group.formulation in discrete.CELLS:
            for k, cell_type in enumerate(types):
                mine = cells[(cells >= starts[k]) & (cells < starts[k + 1])]
                if mine.size:
                    keys = tuple((kw, f"{group.name}.{kw}") for kw in group.values)
                    conn = mesh.cells[cell_type][mine - starts[k]]
                    springs.append(_Discrete(group.formulation, cell_type, mine, conn, keys))
            continue
        material = checked.material[cells]
        by_law = {}                                     # law -> its materials among those of the cells, in order
        for m in np.unique(material):
            by_law.setdefault(laws[checked.materials[m]], []).append(m)
        hypothesis = None if group.formulation == "solid" else group.formulation
        key = group.thickness
        for law, members in by_law.items():
            of_law = cells if len(by_law) == 1 else cells[np.isin(material, members)]
            for k, cell_type in enumerate(types):
                mine = of_law[(of_law >= starts[k]) & (of_law < starts[k + 1])]
                if mine.size:
                    gauss = _REDUCED.get(cell_type) if group.integration == "reduced" else None
                    blocks.append((cell_type, mine, mesh.cells[cell_type][mine - starts[k]], hypothesis, law, key,
                                   _reference(cell_type, gauss), group.name, group.integration))
    _check_sides(mesh, shells)
    _check_hanging(mesh, shells)
    _check_middles(mesh, shells)
    springs = shells + springs
    reduced = [b for b in blocks if b[6] is not references[b[0]]]
    for cell_type, mine, conn, *_, ref, _, _ in reduced:             # the full rule is checked above
        _check_jacobians(mesh, [ref], [conn], dim, mine)
    skin = mesh.boundary() if reduced else None
    for name, cell_type in dict.fromkeys((b[7], b[0]) for b in reduced):       # per declaration and type, all laws
        group, k = next(g for g in checked.groups if g.name == name), types.index(cell_type)
        mine = group.cells[(group.cells >= starts[k]) & (group.cells < starts[k + 1])]
        _warn_spurious(name, cell_type, mine[_shared_directions(skin, cell_type, mine) < dim - 1], dim)
    order = np.concatenate([*(b[1] for b in blocks), *(b.cells for b in springs)])
    inverse = None if np.array_equal(order, np.arange(mesh.n_cells)) else np.argsort(order, kind="stable")

    # the materials of the cells
    used = [i for i in range(len(checked.materials)) if (checked.material == i).any()]
    material_names = [checked.materials[i] for i in used]
    material_cells = tuple(np.flatnonzero(checked.material == i) for i in used)
    concatenated = np.concatenate([*material_cells, np.flatnonzero(checked.material < 0)])    # the discrete cells last
    material_inverse = None if np.array_equal(concatenated, np.arange(mesh.n_cells)) else \
        np.argsort(concatenated, kind="stable")

    # the axes of the materials (task T03.4): the frames that the assignments name (their named values in the
    # declarations, `Setup.build`), and the frame of each cell of each block (-1: none; None, a block without any)
    material_frames = tuple(_MaterialFrame(name, declarations[name].given["shape"],
                                           tuple(f"{name}.{keyword}" for keyword in declarations[name].values),
                                           tuple(checked.frame_numbers.get(name, {}).values()))
                            for name in checked.frames)
    cell_frames = ()
    if material_frames:
        cell_frames = tuple(None if (checked.cell_frame[b[1]] < 0).all() else checked.cell_frame[b[1]].copy()
                            for b in blocks)
        for index in cell_frames:
            if index is not None:
                index.setflags(write=False)

    # the dofs: prescribed by the displacements, dropped on the nodes of no cell (but along the components that a
    # linear relation names), the slaves of the relations eliminated master-slave
    in_cells = np.zeros(mesh.n_nodes, dtype=bool)
    in_cells[mesh.used_nodes()] = True
    dpn = checked.prescribed.shape[1]                      # the dofs of a node: dim, or 6 with rotations (T04.3)
    alive = in_cells[:, None] | checked.named                              # [n_nodes, d]: the dofs of the model
    if dpn == 6:                                           # the rotations: those of the nodes that an element turns
        alive = np.concatenate([alive[:, :3], np.broadcast_to(checked.rotating[:, None], (mesh.n_nodes, 3))], axis=1)
    held = (checked.prescribed >= 0) & alive
    eliminated = held | ~alive
    relations = _equations(checked.relations, mesh.n_nodes, dpn)
    try:
        dofmap = DofMap.build(mesh.n_nodes, [(np.flatnonzero(eliminated[:, c]), (_COMPONENTS[c],)) for c in range(dpn)],
                              dofs_per_node=dpn, relations=relations[:2] if relations else None)
    except _SingularRelations as error:
        owners = list(dict.fromkeys(relations[2][k] for k in error.equations)) or \
            list(dict.fromkeys(relations[2]))
        raise ValueError(f"{', '.join(owners)}: {error}; check these declarations") from None
    if relations:
        _log.info("relations: %d equations (%s), %d slave dofs eliminated", relations[0].shape[0],
                  ", ".join(dict.fromkeys(relations[2])), relations[1].size)
    lifting = []
    for i, d in enumerate(checked.displacements):
        for component in _amplitudes(d):
            if component.endswith("_force") or d.name in checked.turned:     # driven by a force, in a frame: relations
                continue
            c = _COMPONENTS.index(component)
            nodes = np.flatnonzero((checked.prescribed[:, c] == i) & alive[:, c])
            if nodes.size:
                lifting.append((f"{d.name}.{component}", nodes, dpn * nodes + c))
    forces = []
    driven = []
    for r in checked.relations:                                 # the force of a support driven by a force
        if r.force is not None:
            column = int(r.columns[0])
            master = np.asarray([r.master], dtype=np.int64)
            forces.append((r.force, master, dpn * master + column, None, None))
            driven.append((r.force, np.unique(np.append(r.nodes.ravel(), r.master)), column, int(r.master)))
    for d in declarations.values():
        if d.kind != "force":
            continue
        found = d.found["nodes"]
        dead = int((~alive[found].any(axis=1)).sum())                     # those of no cell carry no dof
        if dead:
            _log.info("force %r: %d of its nodes are in no cell, left out (a total force is split over the others)",
                      d.name, dead)
        if d.name in checked.turned:                                      # in a frame: one entry per global component
            turned = checked.turned[d.name]
            nodes = turned.nodes
            for component in _amplitudes(d):
                e, first = turned.directions(component), 3 * component.startswith("r")
                for c in np.flatnonzero((e != 0.0).any(axis=0)):
                    forces.append((f"{d.name}.{component}", nodes, dpn * nodes + first + c,
                                   nodes.size if d.given["total"] else None, e[:, c]))
            continue
        for component in _amplitudes(d):
            c = _COMPONENTS.index(component)
            nodes = found[alive[found, c]]        # a node of no cell keeps only the components that a relation names
            if nodes.size < found.size - dead:
                _log.info("force %r: %d of its nodes are in no cell and no relation names their %s: left out along "
                          "%s (a total force is split over the others)", d.name, found.size - dead - nodes.size,
                          component, component)
            if nodes.size:                        # (`Setup._check` refuses a force with no dof at all)
                forces.append((f"{d.name}.{component}", nodes, dpn * nodes + c,
                               nodes.size if d.given["total"] else None, None))
    if relations:                     # a load whose dofs reach no free dof through T would go to the reactions only
        reached = {}
        for key, _, dofs, _, weights in forces:
            name = key.rsplit(".", 1)[0]
            reached[name] = reached.get(name, False) or (name not in checked.turned and dofmap._reached(dofs).size > 0)
        for name, turned in checked.turned.items():
            if name in reached:
                reached[name] = _moves(dofmap, [(key, dofs, weights) for key, _, dofs, _, weights in forces
                                                if key.rsplit(".", 1)[0] == name])
        for key, _, column, master in driven:
            if not reached[key.rsplit(".", 1)[0]]:
                raise ValueError(f"displacement {key.rsplit('.', 1)[0]!r}: the master of its support driven by a force "
                                 f"(node {master}, {_COMPONENTS[column]}) reaches no free dof: linear relations tie it "
                                 "to prescribed dofs, so that its force would only go to the reactions; drive a free "
                                 "dof, or prescribe the support")
        lost = [name for name, any_free in reached.items() if not any_free]
        if lost:
            raise ValueError(f"force {lost[0]!r}: every dof it loads is the slave of linear relations whose masters "
                             "are prescribed (or prescribed, or on a node in no cell); the force would only go to the "
                             "reactions: load a dof that they leave free, or release a support of their masters")

    # the initial velocities: the free dofs that each one gives, the first declaration of a dof holding it
    velocities = []
    settled = checked.supported is not None          # projected (`Structure._free`): the dof eliminated gives its part
    for i, d in enumerate(checked.velocities):
        for component in d.values:
            c = _COMPONENTS.index(component)
            nodes = np.flatnonzero((checked.velocity[:, c] == i) & alive[:, c] & ~held[:, c] &
                                   (settled | ~dofmap._dependent.reshape(-1, dpn)[:, c]))
            if nodes.size:
                velocities.append((f"{d.name}.{component}", nodes, dpn * nodes + c, None))
    if checked.started is not None:                      # those of the nodes with a frame (`model._frames.started`)
        velocities += checked.started.entries

    # the distributed loads: the facets of each pressure by type, the cells of each component of a gravity
    pressures = tuple((f"{d.name}.p", _reference(facet_type), nodes, d.found["facets"][index, 0])
                      for d in declarations.values() if d.kind == "pressure"
                      for facet_type, nodes, index in _facet_blocks(mesh.cells, d.found["facets"]))
    gravities = tuple((f"{d.name}.{component}", d.found["cells"], _COMPONENTS.index(component))
                      for d in declarations.values() if d.kind == "gravity" for component in _amplitudes(d))

    # the contacts
    hypotheses = [b[3] for b in blocks]
    axisymmetric = "axisymmetric" if "axisymmetric" in hypotheses else None
    contacts = [d for d in declarations.values() if d.kind == "contact"]
    pairs, unheld, drive_holds = (), None, False
    if contacts:
        nodes = mesh.nodes[:, :dim]
        bodies = [b[2] for b in blocks] + [b.connectivity for b in springs if b.connectivity.shape[1] == 2]
        # a spring to the ground holds its node along its components of a stiffness > 0 (as declared: a number, or one
        # per cell)
        declared = {f"{d.name}.{k}": v for d in declarations.values() for k, v in d.values.items()}
        grounded = eliminated.copy()
        for b in springs:
            if b.formulation == "spring" and b.connectivity.shape[1] == 1:
                for k, name in b.keys:
                    if k in _COMPONENTS[:grounded.shape[1]]:
                        stiff = np.broadcast_to(np.asarray(_values.take(declared[name], b.cells)) > 0, b.cells.shape)
                        grounded[b.connectivity[stiff, 0], _COMPONENTS.index(k)] = True
        unheld = _contact._unheld(nodes, bodies, grounded, axisymmetric,  # static_analysis raises it
                                  relations[0] if relations else None)
        if unheld is not None and driven:      # held with the masters of the supports driven by a force: the contact
            masters = grounded.copy()          # and those forces hold the body (a reduced model takes it)
            for _, _, column, master in driven:
                masters[master, column] = True
            drive_holds = _contact._unheld(nodes, bodies, masters, axisymmetric,
                                           relations[0] if relations else None) is None
            if drive_holds:
                unheld += ("; here a support driven by a force holds it with the contact: its static analysis takes a "
                           "reduced model (dj.reduction.static_basis(structure, [...]) holds the free motion of its "
                           "masters, without stiffness, which the contact holds: concatenate_basis(..., "
                           "orthonormal=M), then dj.reduction.reduce(basis, structure)), or impose the displacement "
                           "of the support")
        scale = float(np.ptp(nodes[mesh.used_nodes()], axis=0).max())
        pairs = tuple(_contact._declared(d, declarations[d.found["rigid"]] if d.found["rigid"] is not None else None,
                                         mesh.cells, nodes, scale, _reference) for d in contacts)
        _contact._check_methods(pairs)

    # the checks of the given values that are not traced (those of the declarations, `model._values.merged`)
    checks = {}
    for d in declarations.values():
        if d.kind == "elements" and "thickness" in d.values:
            checks[f"{d.name}.thickness"] = ("positive", d.found["cells"])
            if "drilling" in d.values:                                 # a shell
                checks[f"{d.name}.drilling"] = ("positive", d.found["cells"])
                checks[f"{d.name}.thickness"] = rule = _thickness_rule(mesh, d, shells)
                _values._check(np.asarray(d.values["thickness"]), rule, f"elements {d.name!r}: thickness=")
                _check_strips(mesh, d, shells)
        elif d.kind == "contact":
            slave = np.unique(next(p.facets for p in pairs if p.contact == d.name))
            checks[f"{d.name}.penalty"] = ("positive", slave)
            if "friction" in d.values:
                checks[f"{d.name}.friction"] = ("nonnegative", slave)
            if "axis" in d.values:                                     # the axis of a master that turns
                checks[f"{d.name}.axis"] = ("nonzero", None)
        elif d.kind == "rigid":                        # by its shape (`contact.SHAPES`), the axis of its rotation
            checks.update({f"{d.name}.{keyword}": ("positive" if keyword == "radius" else "nonzero", None)
                           for keyword in d.values if keyword not in ("point", "angle")})
        elif d.kind == "material":                     # rho and the damping >= 0
            checks.update({f"{d.name}.{keyword}": ("nonnegative", None) for keyword in ("rho", *_DAMPED)
                           if keyword in d.values})
        elif d.kind == "damping":
            checks.update({f"{d.name}.{keyword}": ("nonnegative", None) for keyword in d.values})
        elif d.kind == "spin" and "axis" in d.values:
            checks[f"{d.name}.axis"] = ("nonzero", None)
        elif d.kind == "spin" and axisymmetric:          # its axis is the model's: the point stays at the origin
            checks[f"{d.name}.point"] = ("zero", "in an axisymmetric model the axis of a spin is that of the model, "
                                                 "y at x = 0: leave the point at the origin")
        if d.kind == "elements" and d.given["formulation"] in discrete.CELLS:      # a stiffness, a mass: >= 0
            checks.update({f"{d.name}.{keyword}": ("nonnegative", None) for keyword in d.values})
        if d.kind == "elements" and d.given["formulation"] in beam.CELLS:          # a section: > 0, an orientation
            checks.update({f"{d.name}.{keyword}": ("positive", d.found["cells"]) for keyword in d.values
                           if keyword != "orientation"})                           # that leaves the axis of each cell
            if "orientation" in d.values:
                key = f"{d.name}.orientation"
                mine = [b for b in springs if ("orientation", key) in b.keys]
                conn = np.concatenate([b.connectivity for b in mine])
                delta = mesh.nodes[conn[:, 1]] - mesh.nodes[conn[:, 0]]
                checks[key] = ("transverse", (delta / np.linalg.norm(delta, axis=1)[:, None],
                                              np.concatenate([b.cells for b in mine])))
        if d.kind == "material" and laws[d.name] in materials._REFUSALS and d.name in material_names:
            keys = tuple(f"{d.name}.{p}" for p in materials._parameters(laws[d.name]))
            checks[keys] = ("law", materials._REFUSALS[laws[d.name]], material_cells[material_names.index(d.name)],
                            d.name)
    for f in material_frames:                   # orthonormal and right-handed axes, a nonzero axis (and `_off_axis`)
        if f.name in checked.frame_numbers:     # a frame of the nodes too: no named value, and why
            why = (f"the frame {f.name!r} gives the axes of the material of the assignments "
                   f"{checked.frame_owners[f.name]} and those of the components of the nodes of "
                   f"{', '.join(checked.frame_supports[f.name])}, which are numbers of the build (their relations, "
                   "their directions): its axes are the numbers of its declaration, not a value given or traced (the "
                   "material would turn, and not the supports); to sweep the axes of the material, give its "
                   f"assignments a frame of their own, setup.frame({f.name + '_material'!r}, ...) with the same "
                   "numbers")
            for keyword in checked.frame_numbers[f.name]:
                checks[f"{f.name}.{keyword}"] = ("fixed", why)
        elif f.shape == "rectangular":
            checks[f.keys[0]] = ("refusal", _frames.skewed)
        elif len(f.keys) == 2:
            checks[f.keys[1]] = ("nonzero", None)

    # the dampings: those that take cells, and the damping of every cell (None: one damping takes them all)
    taking = np.flatnonzero(checked.damping.any(axis=0))                   # [r]: the contributors that have cells
    damping = tuple(checked.dampings[i].name for i in taking) or None
    damping_global = next((checked.dampings[i].name for i in taking if checked.dampings[i].kind == "damping"), None)
    damping_cells = damping_slots = None
    if damping is not None:                       # the damping of the structure apart: it takes every cell, `_damping`
        regional = np.array([name != damping_global for name in damping], dtype=bool)  # (a name is unique)
        rows = checked.damping[:, taking][:, regional]                      # [n_cells, r]: what each cell has
        has = rows.any(axis=1)
        slots, slot_of = np.unique(~rows[has], axis=0, return_inverse=True)  # in the order of ``damping``
        position = np.flatnonzero(regional)
        damping_slots = tuple(tuple(position[np.flatnonzero(~row)].tolist()) for row in slots)
        if damping_slots and not (len(slots) == 1 and has.all()):           # else one slot takes every cell: None
            damping_cells = np.full(rows.shape[0], -1, dtype=np.int64)
            damping_cells[has] = slot_of.reshape(-1)

    # the spins (task T06.1): the spin of the cells of each block, None for a block of no spinning cell
    spins, spin_cells = (), None
    if checked.spinning is not None:
        spins = tuple((d.name, f"{d.name}.speed", f"{d.name}.axis" if "axis" in d.values else None,
                       None if axisymmetric else f"{d.name}.point")     # axisymmetry: the origin, P = 0
                      for d in declarations.values() if d.kind == "spin")
        spin_cells = tuple(checked.spinning[b[1]] if (checked.spinning[b[1]] >= 0).any() else None for b in blocks)

    topology = _Topology(
        mesh=mesh, tree=tree, declarations=declarations, places=places, checks=checks, spins=spins,
        spin_cells=spin_cells,
        references=tuple(b[6] for b in blocks), full_references=tuple(references[b[0]] for b in blocks),
        connectivities=tuple(b[2] for b in blocks), discrete=tuple(springs),
        cells=tuple(b[1] for b in blocks), inverse=inverse, hypotheses=tuple(hypotheses),
        integrations=tuple(b[8] for b in blocks),
        laws=tuple(b[4] for b in blocks), densities=tuple(_density(b[4], b[3]) for b in blocks),
        linear=tuple(b[4] in materials._LINEAR for b in blocks),
        parameters=tuple(materials._parameters(b[4]) for b in blocks),
        thickness_keys=tuple(b[5] for b in blocks), dofmap=dofmap, prescribed=held.reshape(-1), contacts=pairs,
        contact_hypothesis=axisymmetric, materials=tuple(material_names),
        material_laws=tuple(laws[name] for name in material_names),
        material_cells=material_cells, material_inverse=material_inverse,
        lifting=tuple((key, nodes) for key, nodes, _ in lifting),
        lifting_dofs=np.concatenate([dofs for *_, dofs in lifting]) if lifting else None,
        forces=tuple((key, nodes, count) for key, nodes, _, count, _ in forces),
        force_dofs=np.concatenate([dofs for _, _, dofs, _, _ in forces]) if forces else None,
        force_weights=_all_weights(w for *_, w in forces),
        pressures=pressures, gravities=gravities, dropped=checked.orphans,
        velocities=tuple((key, nodes) for key, nodes, _, _ in velocities),
        velocity_dofs=np.concatenate([dofs for _, _, dofs, _ in velocities]) if velocities else None,
        velocity_weights=None if checked.started is None else tuple(w for *_, w in velocities),
        damping=damping, damping_cells=damping_cells, damping_slots=damping_slots, damping_global=damping_global,
        unheld=unheld, drive_holds=drive_holds,
        relation_values=tuple((r.value, r.nodes[:, 0]) for r in checked.relations if r.nodes.shape[0]),
        relation_owners=tuple(r.owner for r in checked.relations if r.nodes.shape[0]),
        lifted=bool(lifting) or (dofmap._relations is not None and (
            dofmap._relations.held_rows.size > 0 or any(r.value is not None for r in checked.relations))),
        driven=tuple(driven), bonds=checked.bonds, bonds_asked=checked.asked,
        material_frames=material_frames, cell_frames=cell_frames,
        **_framed(checked, declarations, relations, dofmap, mesh.nodes[mesh.used_nodes()]))
    _refuse_massless_stiffness(mesh, blocks, springs, eliminated, relations[1] if relations else (),
                               lambda stiff: _connections.determined(dofmap, stiff, in_cells, checked.relations,
                                                                     relations[2] if relations else (),
                                                                     np.asarray(mesh.nodes)))
    try:
        carried = None if dpn != 6 else [(0, 1, 2)] * len(topology.connectivities) + [
            tuple(range(6)) if b.formulation in _TURNING else
            ((0, 1, 2), (3,), (4,), (5,)) if any(k in discrete.ROTATIONS for k, _ in b.keys) else (0, 1, 2)
            for b in springs]                # a spring, a mass: the rotations are diagonal; a beam, a shell: coupled
        assembler = Assembler.build([*topology.connectivities, *(b.connectivity for b in springs)], dofmap, carried)
    except ValueError as error:
        if dofmap._relations is None or "empty column" not in str(error):
            raise
        raise ValueError(f"{error}: a node of no cell whose dof a relation names is reached by no cell through the "
                         f"relations ({', '.join(topology.relation_owners)}): make it the master of a slave in a cell, "
                         "or prescribe it") from None
    values = {f"{d.name}.{keyword}": jnp.asarray(value) for d in declarations.values()
              for keyword, value in d.values.items()}
    geometry, radii, contact_geometry, *others = _geometry(topology, jnp.asarray(mesh.nodes))
    _off_axis(topology, others[-1], checked, mesh, dim)
    structure = Structure(geometry, radii, assembler, topology, contact_geometry, values, *others)
    if _log.isEnabledFor(logging.INFO):
        jax.block_until_ready(structure.geometry)
        counts = {t: sum(b[1].size for b in blocks if b[0] == t) + sum(b.cells.size for b in springs
                                                                        if b.cell_type == t) for t in types}
        cells = ", ".join(f"{_say.count(n)} {t}" for t, n in counts.items() if n)
        planar = "".join(f", {h}" for h in dict.fromkeys(hypotheses) if h is not None)
        reduced = sum(b[1].size for b in blocks if b[6] is not references[b[0]])
        planar += f", {_say.count(reduced)} in reduced integration" if reduced else ""
        bbar = sum(b[1].size for b in blocks if b[8] == "bbar")
        planar += f", {_say.count(bbar)} in mean dilatation" if bbar else ""
        prescribed = int(held.sum())
        dropped = f"; {_say.counted(checked.orphans.size, 'node')} in no cell (dropped)" if checked.orphans.size else ""
        relations = f", {dofmap._relations.size} slaves of relations" if dofmap._relations is not None else ""
        n_m = sum(d.kind == "material" for d in declarations.values())
        n_p, n_g = (sum(d.kind == kind for d in declarations.values()) for kind in ("pressure", "gravity"))
        loads = (f"; {n_p} pressure{'s' * (n_p > 1)} on {sum(p[2].shape[0] for p in pressures)} facets"
                 if n_p else "") + (f"; {n_g} gravit{'ies' if n_g > 1 else 'y'}" if gravities else "")
        _log.info("structure: %s, %s (%s%s)%s; %s; %s of %s%s; %s", _say.counted(mesh.n_nodes, "node"),
                  _say.counted(structure.n_cells, "cell"), cells, planar, dropped, _say.counted(n_m, "material"),
                  _say.counted(dofmap.n_free, "free dof"), _say.count(dofmap.n_dofs), _contacts_text(pairs),
                  _say.took(time.perf_counter() - began))
        _log.debug("structure: %s; %s, %s free, %s prescribed%s; %s in K and M%s; %s",
                   _say.counted(len(blocks) + len(springs), "block"), _say.counted(dofmap.n_dofs, "dof"),
                   _say.count(dofmap.n_free), _say.count(prescribed), relations,
                   _say.counted(assembler.pattern.nnz, "nonzero"), loads, _say.counted(len(values), "named value"))
        with jax.ensure_compile_time_eval():            # the summary of each contact once (its line, its detail)
            summaries = _contact._summaries(structure)
        for text, headline in summaries:
            _log.info("%s\n%s", headline, text)
    return structure


# ------------------------------------------------------------------------------------------- shared helpers
def _refuse_massless_stiffness(mesh: Mesh, blocks: list, springs: list, eliminated: np.ndarray, slaves=(),
                               connected=None) -> None:
    """Refuse the nodes that point masses touch and that have a free dof which no cell gives a stiffness (K would be
    singular there: the displacement is undetermined). A continuous cell stiffens the translations of its nodes; a
    spring only those of its keywords (``x``, ``y``, ``z``, ``rx``, ``ry``, ``rz``) and, for ``axial`` and a truss,
    those along which its direction does not vanish; a beam and a shell the six dofs of their nodes. A dof held by a
    displacement is accepted (its mass goes to the reactions only), and so is a slave of a linear relation (``slaves``:
    global dofs), which is determined by its masters. The check is per component, not a rank: a mass at the end of one
    inclined truss (or axial spring) passes it, its transverse displacement a mechanism that a modal analysis gives as a
    zero eigenvalue and that a static or implicit solve meets at the factorization (« singular »). A rank per node would
    refuse the free bodies that the modal analysis takes (two masses on one inclined spring, T04.2): review of T04.6,
    the limit kept and documented. ``connected(stiff)`` returns the free dofs of the reference nodes of the
    connections, determined by the nodes that they tie (by a rank there: `_connections.determined`)."""
    dim = eliminated.shape[1]
    stiff = np.zeros((mesh.n_nodes, dim), dtype=bool)
    for b in blocks:
        stiff[b[2].ravel(), :3] = True                  # a solid stiffens the translations of its nodes only
    for b in springs:
        if b.formulation in _TURNING:                   # a beam, a shell stiffens the six dofs of its nodes
            stiff[b.connectivity.ravel()] = True
            continue
        if b.formulation not in ("spring", "truss"):
            continue
        keywords = {keyword for keyword, _ in b.keys} | ({"axial"} if b.formulation == "truss" else set())
        on = np.zeros(dim, dtype=bool)
        for c, name in enumerate(_COMPONENTS[:dim]):
            on[c] = name in keywords
        rows = np.broadcast_to(on, (b.connectivity.shape[0], dim)).copy()
        if "axial" in keywords and b.connectivity.shape[1] == 2:
            delta = mesh.nodes[b.connectivity[:, 1]] - mesh.nodes[b.connectivity[:, 0]]
            size = min(dim, 3) if dim != 2 else 2
            rows[:, :size] |= np.abs(delta[:, :size]) > 1e-12 * max(np.abs(delta).max(), 1e-300)
        for k in range(b.connectivity.shape[1]):
            np.logical_or.at(stiff, b.connectivity[:, k], rows)
    massed = np.zeros(mesh.n_nodes, dtype=bool)
    for b in springs:
        if b.formulation == "point_mass":
            massed[b.connectivity.ravel()] = True
    determined = stiff | eliminated
    if len(slaves):
        determined.reshape(-1)[np.asarray(slaves, dtype=int)] = True
    if connected is not None:
        determined.reshape(-1)[connected(stiff)] = True
    if dim == 6:                      # a rotation that turns (not eliminated) needs the stiffness of a spring
        loose = np.flatnonzero((~determined[:, 3:]).any(axis=1))
        if loose.size:
            shown = loose[:5].tolist() if mesh.node_ids is None else mesh.node_ids[loose[:5]].tolist()
            names = sorted({_COMPONENTS[3 + c] for c in np.flatnonzero((~determined[loose, 3:]).any(axis=0))})
            raise ValueError(f"{loose.size} nodes have a free rotation ({'/'.join(names)}) that no spring stiffens, "
                             f"e.g. {'nodes' if mesh.node_ids is None else 'ids'} {shown}: the springs and masses "
                             "that turn a node free its three rotations; give a spring the keyword of each "
                             "(rx=, ry=, rz=), or hold them with Setup.displacement(rx=0, ry=0, rz=0)")
    alone = np.flatnonzero(massed & ~determined.all(axis=1))
    if alone.size:
        shown = alone[:5].tolist() if mesh.node_ids is None else mesh.node_ids[alone[:5]].tolist()
        raise ValueError(f"{alone.size} nodes have a point mass and a free dof that no cell and no spring stiffens, "
                         f"e.g. {'nodes' if mesh.node_ids is None else 'ids'} {shown}: their displacement is "
                         "undetermined; join them to a body by a spring (formulation='spring', with the keywords of "
                         "every free direction), or hold them with a displacement")


def _equations(relations, n_nodes: int, dim: int) -> tuple:
    """``(C, slaves, owners)`` of the linear relations (`model.setup._Relation`, in their order): C [m, n_dofs] the
    coefficients of the equations (SciPy CSR), ``slaves`` [m] the global dof of the first term of each, ``owners`` [m]
    the declaration of each (its messages); () without equation."""
    rows, cols, vals, slaves, owners = [], [], [], [], []
    m = 0
    for r in relations:
        count = r.nodes.shape[0]
        if not count:
            continue
        dofs = dim * r.nodes + r.columns                                       # [equations, terms]
        rows.append(np.repeat(m + np.arange(count), dofs.shape[1]))
        cols.append(dofs.ravel())
        vals.append(np.broadcast_to(r.coefficients, dofs.shape).ravel())
        slaves.append(dofs[:, 0])
        owners += [r.owner] * count
        m += count
    if not m:
        return ()
    C = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, n_nodes * dim))
    C.eliminate_zeros()                                   # the zeros of the offsets of a connection, of a bond
    return C, np.concatenate(slaves), owners


def _framed(checked, declarations: dict, relations: tuple, dofmap, nodes: np.ndarray) -> dict:
    """The fields of `_Topology` of the declarations in a frame (``checked``: `Setup._checked`, ``relations``:
    `_equations`, ``nodes`` the coordinates of the nodes of the cells), {} without any."""
    if not checked.turned:
        return {}
    fields = {"turned": tuple((f"{declarations[name].kind} {name!r}", t.frame, t.nodes, t.axes)
                              for name, t in checked.turned.items() if t.frame.given["shape"] == "cylindrical"
                              and any(c in _amplitudes(declarations[name]) for c in ("x", "y", "rx", "ry")))}
    if checked.supported is None:
        return fields
    fields.update(tangents=checked.supported.tangent, frames_asked=checked.supported.asked)
    held = [(s.nodes, s.directions) for s in checked.supported.supports if s.block == 0]
    if held:
        fields["supports"] = tuple(np.concatenate(x) for x in zip(*held))
    if checked.supported.tangent is not None:
        fields["settling"] = _frames.settling(checked.relations, relations[1], dofmap,
                                              float(np.linalg.norm(nodes - nodes.mean(axis=0), axis=1).max()))
        dofs, P = checked.supported.tangent
        support = np.concatenate([np.full(r.nodes.shape[0], r.support) for r in checked.relations])
        brought = (sp.diags((~support).astype(float)) @ relations[0]).tocsc()[:, dofs.ravel()].T
        brought = sp.coo_matrix(brought)
        kept = np.abs(brought.data) > 1e-14
        if kept.any():
            fields["frame_ties"] = (brought.row[kept].astype(np.int64), brought.col[kept].astype(np.int64),
                                    brought.data[kept])
    return fields


def _all_weights(weights):
    """The weights of the entries of a load, () -> None when none has any (no frame: `_weighted` is not called)."""
    weights = tuple(weights)
    return None if all(w is None for w in weights) else weights


def _moves(dofmap: DofMap, entries: list) -> bool:
    """Whether the forces of ``entries`` (key, dofs, weights), those of one declaration in a frame, load a free dof: the
    directions e of one component at each node, T^T e not zero."""
    T, components = dofmap._transform(), {}
    for key, dofs, weights in entries:
        components.setdefault(key, []).append((np.arange(dofs.size), dofs, weights))
    for pieces in components.values():
        rows, dofs, weights = (np.concatenate(x) for x in zip(*pieces))
        loads = sp.csr_matrix((weights, (rows, dofs)), shape=(rows.max() + 1, dofmap.n_dofs)) @ T
        if loads.nnz and np.abs(loads.data).max() > 1e-10:
            return True
    return False


def _contacts_text(pairs) -> str:
    if not pairs:
        return ""
    removed = sum(p.removed.size for p in pairs)
    return f"; {_say.counted(len(pairs), 'contact')}, {_say.counted(sum(p.slave.size for p in pairs), 'pair')}" + (
        f" ({_say.count(removed)} slave nodes outside their master, without pair)" if removed else "")


def _warn_spurious(name: str, cell_type: str, alone: np.ndarray, dim: int) -> None:
    """Say at WARNING level the cells ``alone`` of the elements ``name`` in reduced integration that share a facet with
    another cell in fewer than ``dim - 1`` of their directions (`model.mesh._shared_directions`): a cell alone, a row or
    a column one cell across, whose reduced rule leaves spurious zero-energy modes."""
    if not alone.size:
        return
    where = "in none of their two directions" if dim == 2 else "in fewer than two of their three directions"
    _log.warning("elements %r: %d %s cells in reduced integration have another cell across a facet %s (a cell alone, "
                 "a row or a column one cell across), e.g. cells %s: the reduced rule leaves them spurious "
                 "zero-energy modes (a singular stiffness, zero frequencies); keep the full rule on them, "
                 "setup.elements(name, cells=..., integration='full')", name, alone.size, cell_type, where,
                 alone[:5].tolist())


def _check_jacobians(mesh: Mesh, references, connectivities, dim: int, cells=None) -> None:
    """Refuse the cells with a non-positive Jacobian at a quadrature point of their rule: the full rule of every
    type, then the reduced rule of the blocks in reduced integration (``cells``: their global indices, named by the
    message)."""
    for ref, conn in zip(references, connectivities):
        det = solid.jacobian_determinants(ref, mesh.nodes[conn][..., :dim])
        bad = np.flatnonzero((det <= 0.0).any(axis=1))
        if bad.size and cells is not None:
            raise ValueError(f"{bad.size} {ref.name} cells in reduced integration have a non-positive Jacobian at a "
                             f"point of the reduced rule ({ref.n_points} points), positive at those of the full "
                             f"rule, e.g. cells {cells[bad][:5].tolist()}: too distorted for the reduced rule; keep "
                             "integration='full' on them")
        if bad.size:
            order = "counter-clockwise in (x, y)" if dim == 2 else "inverted or badly ordered nodes"
            raise ValueError(f"{bad.size} {ref.name} cells have a non-positive Jacobian ({order}), "
                             f"e.g. cells {bad[:5].tolist()}")


def _check_shells(mesh: Mesh, name: str, blocks: list) -> None:
    """Refuse the cells of the shell ``blocks`` of the elements ``name`` whose Jacobian on their mean plane is not
    positive at a corner (a non-convex quad4, a cell of zero area) or, for a quad8 and a tri6, at a node or a point (a
    cell that folds, a middle node out of its place), and say at WARNING level the quad4 far from their
    plane (`_WARPED`)."""
    for b in blocks:
        x = mesh.nodes[b.connectivity]
        bad = np.flatnonzero((shell.corner_determinants(x) <= 1e-12).any(axis=1))
        if bad.size and b.cell_type in shell.CURVED:
            raise ValueError(f"elements {name!r}: {bad.size} {b.cell_type} shells have no area, or fold (their normal, "
                             "at a node or at an integration point, is at 90 degrees or more from that of the cell), "
                             f"e.g. cells {b.cells[bad[:5]].tolist()}: the corners go around the cell, then the middle "
                             "nodes of its edges in the same order, each near the middle of its edge")
        if bad.size:
            raise ValueError(f"elements {name!r}: {bad.size} {b.cell_type} shells are not convex or have no area (a "
                             "non-positive Jacobian at a corner, on the mean plane of the cell), e.g. cells "
                             f"{b.cells[bad[:5]].tolist()}: the nodes go around the cell, without crossing nor two at "
                             "one place")
        if b.cell_type in shell.CURVED:                          # they follow their nodes: no mean plane
            continue
        warped = shell.warping(x)
        far = np.flatnonzero(warped > _WARPED)
        if far.size:
            _log.warning("elements %r: %d %s shells are warped, their nodes up to %.2g of their size out of their mean "
                         "plane, e.g. cells %s: each is computed flat, tied to its nodes by rigid arms, its curvature "
                         "neglected; refine the mesh there", name, far.size, b.cell_type, warped.max(),
                         b.cells[far[:5]].tolist())


def _check_sides(mesh: Mesh, blocks: list) -> None:
    """Say once, at WARNING level, the shells of ``blocks`` that share an edge and run along it in the same direction:
    their normals are on opposite sides of the surface. An edge of three shells or more is left out: at a junction no
    choice of the normals agrees; and so are two shells on the same nodes (one laid on the other)."""
    if not blocks:
        return
    corners = [np.asarray(b.connectivity[:, :_CORNERS[b.cell_type]], dtype=np.int64) for b in blocks]
    edges = []                                                  # (its two corners, the direction) as one integer
    for start in corners:
        end = np.roll(start, -1, axis=1)
        edges.append(((np.minimum(start, end) * mesh.n_nodes + np.maximum(start, end)) * 2 + (start > end)).ravel())
    edges = np.concatenate(edges)
    ordered = np.sort(edges)
    twice = np.flatnonzero(ordered[1:] == ordered[:-1])
    lines = np.concatenate([[-1], ordered >> 1, [-1]])          # those before and after a pair: another edge
    twice = twice[(lines[twice] != lines[twice + 1]) & (lines[twice + 3] != lines[twice + 1])]
    if not twice.size:
        return
    sizes = [c.shape for c in corners]
    owner = np.repeat(np.arange(sum(n for n, _ in sizes)), np.concatenate([np.full(n, k) for n, k in sizes]))
    order = np.argsort(edges, kind="stable")                    # the cells of the two edges of each pair
    pairs = np.stack([owner[order[twice]], owner[order[twice + 1]]], axis=1)
    corners = np.concatenate([np.pad(c, ((0, 0), (0, 4 - c.shape[1])), constant_values=-1) for c in corners])
    pairs = pairs[(np.sort(corners[pairs[:, 0]], axis=1) != np.sort(corners[pairs[:, 1]], axis=1)).any(axis=1)]
    if pairs.size:
        _log.warning("shells: %d edges are shared by two shells whose normals (the right-hand rule on the order of "
                     "their nodes) are on opposite sides, e.g. cells %s: a pressure on both pushes them in opposite "
                     "directions, and the bottom layer of one is the top layer of the other; reverse the nodes of the "
                     "cells of one side, or load each side by its own faces, (cell, -1) and (cell, -2)",
                     pairs.shape[0], np.concatenate([b.cells for b in blocks])[pairs[0]].tolist())


def _thickness_rule(mesh: Mesh, declaration, blocks: list, coordinates=None) -> tuple:
    """The rule of the thickness of the shells of ``declaration`` (`model._values`): positive, and below 2 R on its
    curved cells (`elements.shell.curvature`), on the nodes of ``mesh`` or at the ``coordinates`` of the cells of each
    block."""
    cells = declaration.found["cells"]
    key = f"{declaration.name}.thickness"
    limits = np.full(mesh.n_cells, np.inf)
    for k, b in enumerate(blocks):
        if ("thickness", key) in b.keys and b.cell_type in shell.CURVED:
            x = mesh.nodes[b.connectivity] if coordinates is None else np.asarray(coordinates[k])
            with np.errstate(divide="ignore"):
                limits[b.cells] = 2.0 / shell.curvature(x)
    return "thickness", (cells, limits[cells])


def _moved_thickness(topology: _Topology, coordinates: tuple, key: str):
    """The rule of the thickness ``key`` (`_thickness_rule`) on the ``coordinates`` of the discrete blocks
    (`Structure.discrete_nodes`): None on those of the build, whose rule is in ``topology.checks``; without limit on
    traced ones."""
    mine = [(b, x) for b, x in zip(topology.discrete, coordinates)
            if b.cell_type in shell.CURVED and ("thickness", key) in b.keys]
    cells = topology.checks[key][1][0]
    if any(isinstance(x, jax.core.Tracer) for _, x in mine):
        return "positive", cells
    if all(np.array_equal(np.asarray(x), topology.mesh.nodes[b.connectivity]) for b, x in mine):
        return None
    declaration = topology.declarations[key.rpartition(".")[0]]
    return _thickness_rule(topology.mesh, declaration, [b for b, _ in mine], [x for _, x in mine])


def _check_moved_shells(topology: _Topology, coordinates: tuple, values: dict) -> None:
    """Refuse the thicknesses ``values`` of a structure that reach the centre of curvature of its curved shells at the
    new ``coordinates`` of its discrete blocks (`Structure.with_nodes`); traced ones cannot be compared: said at WARNING
    level."""
    curved = [(b, x) for b, x in zip(topology.discrete, coordinates) if b.cell_type in shell.CURVED]
    keys = list(dict.fromkeys(dict(b.keys)["thickness"] for b, _ in curved))
    if any(isinstance(x, jax.core.Tracer) for _, x in curved):
        _log.warning("with_nodes: the thicknesses %s are not compared with the radius of curvature of the quad8 and "
                     "tri6 shells on traced coordinates: from twice the radius the section folds on itself, without an "
                     "error", keys)
        return
    for key in keys:
        rule, value = _moved_thickness(topology, coordinates, key), values[key]
        if rule is not None and not isinstance(value, jax.core.Tracer):
            _values._check(np.asarray(value), rule, f"with_nodes: {key}=")


def _check_middles(mesh: Mesh, blocks: list) -> None:
    """Say once, at WARNING level, the straight edges between two quad8 or tri6 of ``blocks`` across which the surface
    turns by 1 to 50 degrees, and by more than within each of the two cells: the facets of a curved surface whose middle
    nodes were left at the middles of the chords (`Mesh.with_degree`), or a moderate fold of the model, which the
    message leaves to the reader. A curved cell with its nodes on the surface turns within itself (the error of its
    interpolation, 1.6 degrees between two cells of 45 degrees of a circle, is not a fold); a sharper fold is one of the
    model. An edge is seen by its middle node, when exactly two cells have it."""
    curved = [b for b in blocks if b.cell_type in shell.CURVED]
    if not curved:
        return
    middles, directors, straight, owner, within = [], [], [], [], []
    for b in curved:
        k, x = _CORNERS[b.cell_type], mesh.nodes[b.connectivity]
        ends, normals = (x[:, :k], np.roll(x[:, :k], -1, axis=1)), shell.normals(x)
        middles.append(b.connectivity[:, k:].ravel())
        directors.append(normals[:, k:].reshape(-1, 3))
        bulge = np.linalg.norm(x[:, k:] - (ends[0] + ends[1]) / 2.0, axis=-1)
        straight.append((bulge <= 1e-6 * np.linalg.norm(ends[1] - ends[0], axis=-1)).ravel())
        owner.append(np.repeat(b.cells, k))
        within.append(np.repeat(np.einsum("eai,ebi->eab", normals, normals).min(axis=(1, 2)), k))      # a cosine
    middles, directors, straight, owner, within = (np.concatenate(v) for v in
                                                   (middles, directors, straight, owner, within))
    order = np.argsort(middles, kind="stable")
    ordered = np.concatenate([[-1], middles[order], [-1]])
    i = np.flatnonzero(ordered[1:-2] == ordered[2:-1])          # the pairs of one node, then those alone on it
    i = i[(ordered[i] != ordered[i + 1]) & (ordered[i + 3] != ordered[i + 1])]
    a, b = order[i], order[i + 1]
    turn = np.abs(np.einsum("pi,pi->p", directors[a], directors[b]))            # the cosine, whatever the sides
    folds = np.flatnonzero(straight[a] & (turn < np.minimum(within[a], within[b])) & (turn < np.cos(np.radians(1.0)))
                           & (turn > np.cos(np.radians(50.0))))
    if folds.size:
        first = folds[0]
        _log.warning("shells: the surface turns by up to %.2g degrees across %d straight edges of quad8 and tri6, e.g. "
                     "between the cells %s: if it is curved there, these cells are flat facets, too stiff; move their "
                     "middle nodes on the surface (mesh.with_degree(2) leaves them at the middles of the straight "
                     "edges); nothing to do for the folds of the part",
                     np.degrees(np.arccos(turn[folds].min())), folds.size,
                     [int(owner[a[first]]), int(owner[b[first]])])


def _check_strips(mesh: Mesh, declaration, blocks: list) -> None:
    """Say at WARNING level the quad8 and tri6 of ``declaration`` in strips one cell wide (their two long edges are
    those of no other cell), curved more than one cell follows: b^2 kappa / t above `_STRIPS`, b the width, kappa the
    twist of the surface along the strip (a blade) or the curvature of its section (a gutter). Their membrane strain
    varies as the square of the place across, and so does what relieves it; one cell has not both, however many
    along."""
    thickness, worst, cells = np.asarray(declaration.values["thickness"]), 0.0, []
    uses = None
    for b in blocks:
        if b.cell_type not in shell.CURVED or ("thickness", f"{declaration.name}.thickness") not in b.keys:
            continue
        if uses is None:                                          # of each node, by the cells of every type
            uses = sum(np.bincount(conn.ravel(), minlength=mesh.n_nodes) for conn in mesh.cells.values())
        k, x = _CORNERS[b.cell_type], mesh.nodes[b.connectivity]
        free = uses[b.connectivity[:, k:]] == 1                                            # [n, k], edge by edge
        if b.cell_type == "quad8":
            strip = free & np.roll(free, 2, axis=1)
        else:                                      # one free edge, the corner before it on another: not at a corner
            rim = np.zeros(mesh.n_nodes, dtype=bool)
            rim[b.connectivity[:, :k][free]] = rim[np.roll(b.connectivity[:, :k], -1, axis=1)[free]] = True
            strip = free & (free.sum(axis=1) == 1)[:, None] & rim[np.roll(b.connectivity[:, :k], 1, axis=1)]
        e, i = np.nonzero(strip)
        if not e.size:
            continue
        normals, x = shell.normals(x)[e], x[e]
        row, after, before = np.arange(e.size), k + (i + 1) % k, k + (i - 1) % k
        along = x[row, (i + 1) % k] - x[row, i]
        across = np.cross(normals[row, k + i], along)
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        width = np.abs(np.einsum("eac,ec->ea", x - x[row, i][:, None], across)).max(axis=1)
        turn = lambda p, q, length: np.abs(np.einsum("ec,ec->e", normals[row, p] - normals[row, q], across)) / length
        opposite = (i - 1) % k if k == 3 else k + (i + 2) % k
        kappa = np.stack([turn(after, before, np.linalg.norm(x[row, after] - x[row, before], axis=1)),
                          turn(opposite, k + i, width)])
        ratios = width ** 2 * kappa / (thickness if thickness.ndim == 0 else thickness[b.cells[e]])
        far = (ratios > np.array(_STRIPS[b.cell_type])[:, None]).any(axis=0)
        if far.any():
            worst = max(worst, float(ratios[:, far].max()))
            cells.append(np.unique(b.cells[e[far]]))
    if cells:
        cells = np.concatenate(cells)
        _log.warning("elements %r: %d quad8 or tri6 shells make strips one cell wide, twisted or curved across their "
                     "width b, e.g. cells %s: b^2 kappa / t up to %.2g, kappa their curvature; one cell does not "
                     "follow their membrane strain: displacements and frequencies off by 10 to 30 %% in quad8, up to "
                     "three times in tri6, however fine along the strip; take at least three cells across",
                     declaration.name, cells.size, cells[:5].tolist(), worst)


def _check_hanging(mesh: Mesh, blocks: list) -> None:
    """Refuse the quad8 and tri6 of ``blocks`` whose middle node is a corner of another cell: a coarser shell beside
    finer ones, which share its two half edges and not its edge (`mesh._refuse_mixed_degrees` sees the shared edges)."""
    middles = [b.connectivity[:, _CORNERS[b.cell_type]:].ravel() for b in blocks if b.cell_type in shell.CURVED]
    if not middles:
        return
    corners = np.zeros(mesh.n_nodes, dtype=bool)
    for cell_type, conn in mesh.cells.items():
        if cell_type in _LINEAR or cell_type in _LINEAR.values():
            corners[conn[:, :_EDGES[cell_type][0] if cell_type in _EDGES else conn.shape[1]]] = True
    hanging = np.unique(np.concatenate(middles))
    hanging = hanging[corners[hanging]]
    if hanging.size:
        named = "" if mesh.node_ids is None else f" (id {mesh.node_ids[hanging[0]]})"
        raise ValueError(f"shells: {hanging.size} middle nodes of quad8 or tri6 are corners of other cells, e.g. the "
                         f"node {hanging[0]}{named}: two smaller cells on one edge, where the displacements do not "
                         "match. Mesh the two sides with the same edges, and one degree: mesh = mesh.with_degree(2)")


def _geometry(topology: _Topology, nodes) -> tuple:
    """Geometry couples (dN_dx, dV) of every block, their radii (axisymmetric) or None, the geometry of the
    contacts, that of the distributed loads (`Structure.load_geometry`) and the dV of the full rule of the blocks
    in reduced integration (`Structure.full_dV`), the coordinates of the nodes of the springs, trusses, beams and
    shells (`Structure.discrete_nodes`), those of the cells of the blocks that spin (`Structure.cell_nodes`) and the
    points of the rule of the stiffness of the cells in a cylindrical frame of a
    material (`Structure.frame_points`, task T03.4)."""
    dim = topology.dofmap.dimension
    nodes = jnp.asarray(nodes)[:, :dim]
    blocks = [solid._block_geometry(ref, nodes[conn], hypothesis)
              for ref, conn, hypothesis in zip(topology.references, topology.connectivities, topology.hypotheses)]
    full_dV = tuple(None if full is ref else _full_weights(full, nodes[conn], hypothesis)
                    for ref, full, conn, hypothesis in zip(topology.references, topology.full_references,
                                                           topology.connectivities, topology.hypotheses))
    radii = tuple(r for *_, r in blocks) if "axisymmetric" in topology.hypotheses else None
    contact = _contact._geometry(topology.contacts, nodes, topology.contact_hypothesis)
    measure = _measure(topology)
    areas = tuple(_area_vectors(ref, nodes[facets], measure) for _, ref, facets, _ in topology.pressures)
    volumes = tuple(_nodal_volumes(ref, nodes[conn], measure) for ref, conn
                    in zip(topology.full_references, topology.connectivities)) if topology.gravities else ()
    springs = tuple(None if b.formulation == "point_mass" else nodes[b.connectivity] for b in topology.discrete)
    spun = topology.spin_cells or (None,) * len(topology.connectivities)       # (task T06.1: f_c from X)
    cells = tuple(nodes[conn] if spin is not None else None for conn, spin in zip(topology.connectivities, spun))
    cells = cells if any(x is not None for x in cells) else ()
    radial = {k for k, f in enumerate(topology.material_frames) if f.shape == "cylindrical" and (f.keys or f.fixed)}
    turning = [index is not None and bool(radial & set(np.unique(index).tolist())) for index in topology.cell_frames]
    points = tuple(_rule_points(ref, nodes[conn]) if wanted else None for ref, conn, wanted
                   in zip(topology.references, topology.connectivities, turning)) if any(turning) else ()
    return (tuple((dN_dx, dV) for dN_dx, dV, _ in blocks), radii, contact, (areas, volumes), full_dV, springs, cells,
            points)


@partial(jax.jit, static_argnums=0)
def _rule_points(ref, coords):
    """The points of the rule ``ref`` (that of the stiffness) of every cell [c, q, d] of node coordinates ``coords``
    [c, n, d]: x_q = sum_a N_a(xi_q) x_a, where a cylindrical frame gives the axes of its material (task T03.4)."""
    return jnp.einsum("qa,cad->cqd", jnp.asarray(ref.N), coords)


def _off_axis(topology: _Topology, points: tuple, checked, mesh: Mesh, dim: int) -> None:
    """Refuse the cylindrical frames of the materials (``topology.material_frames``) whose axis holds a point of the
    rule of a cell that they give axes (``points``: `Structure.frame_points`), where the radial direction does not
    exist (`model._frames.off_axis`); then the rule of the values of such a frame given later, the same test on the
    points of the build (``topology.checks``, `model._values._together`)."""
    if not points:
        return
    scale = float(np.ptp(mesh.nodes[mesh.used_nodes(), :dim], axis=0).max())
    for k, f in enumerate(topology.material_frames):
        if f.shape != "cylindrical" or not (f.keys or f.fixed):
            continue
        pieces = [(np.asarray(x)[index == k], cells[index == k]) for index, x, cells
                  in zip(topology.cell_frames, points, topology.cells) if index is not None and (index == k).any()]
        at = np.concatenate([x.reshape(-1, dim) for x, _ in pieces])
        cells = np.concatenate([np.repeat(c, x.shape[1]) for x, c in pieces])          # the cell of each point
        rule = partial(_frames.off_axis, at, cells, scale)
        numbers = [topology.declarations[f.name].values[key.rpartition(".")[2]] for key in f.keys] or f.fixed
        why = rule(*map(np.asarray, numbers))
        if why is not None:
            raise ValueError(f"frame {f.name!r} of the assignments {checked.frame_owners[f.name]}: {why}")
        if f.keys:
            topology.checks[f.keys] = ("frame", rule, None, f.name)


def _measure(topology: _Topology):
    """The measure of the facets and cells of the distributed loads (`elements.surface.area_vectors`,
    `elements.solid.nodal_volumes`): ``"axisymmetric"`` (2 pi r) in an axisymmetric model, None otherwise (per unit
    thickness in plane)."""
    return "axisymmetric" if "axisymmetric" in topology.hypotheses else None


@partial(jax.jit, static_argnums=(0, 2))
def _full_weights(ref, coords, hypothesis):
    """The dV [c, q] of `elements.solid._block_geometry` alone, for the full rule ``ref`` of a block in reduced
    integration (its gradients, unused, are not computed)."""
    return solid._block_geometry(ref, coords, hypothesis)[1]


@partial(jax.jit, static_argnums=(0, 2))
def _area_vectors(ref, coords, hypothesis):
    """`elements.surface.area_vectors` of every facet [f, n, d] of ``coords`` [f, n, d] (compiled once per facet
    type, measure and count, as `elements.solid._block_geometry`)."""
    return jax.vmap(lambda x: surface.area_vectors(ref, x, hypothesis))(coords)


@partial(jax.jit, static_argnums=(0, 2))
def _nodal_volumes(ref, coords, hypothesis):
    """`elements.solid.nodal_volumes` of every cell [c, n] of ``coords`` [c, n, d]."""
    return jax.vmap(lambda x: solid.nodal_volumes(ref, x, hypothesis))(coords)
