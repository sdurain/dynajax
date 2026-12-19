"""Models: the mesh container, the product tree, the setup of a model and the structure it builds, with its
penalty contacts (planar or solid; `ContactState`) and the stresses and strains of a displacement field
(`Structure.stress_state` -> `StressState`, at the points and averaged at the nodes).

The library has no mesher: meshes come from files (`dyna_jax.exchange.read_deck`, then
`Mesh.from_deck`) or from the caller. `ProductTree.from_deck` reads the assembly -> parts structure
the same file describes; `ProductTree.material_index` maps every mesh cell to a material of its part.
`Mesh.boundary` gives the skin of the mesh (`Boundary`: the facets of one cell, and those between groups).

`Setup` declares a model on a mesh and its tree, one call per line (materials, elements, displacements, forces,
pressures, gravity, rigid bodies, contacts, initial velocities, damping), on regions named by one rule
(`model._regions`: part paths, element, node and facet sets); every number it is given is a named value
``"<declaration>.<keyword>"``. ``setup.build()`` gives the `Structure`, whose K, M (consistent or lumped), load,
energies and states take these values, optional and partial (``structure.values``). The contacts are declared in
the setup (``Setup.rigid``, ``Setup.contact``): `ContactState` is the state of their pairs (their gaps, normal and
tangential forces, statuses...; ``structure.contact_pairs(name)`` the pairs of one contact), and `STATUSES` the
statuses of a pair, `OPEN`, `STUCK` and `SLIDING` by name (``state.status == SLIDING``).

`MatrixModel` is the model of matrices given without a mesh (K, M, C and the shapes of the loads: the export of
another code, an academic model of masses and springs), which ``analysis.static_analysis`` and
``analysis.transient_analysis`` take in place of a structure (task TR3).
"""
from dyna_jax.model.contact import OPEN, SLIDING, STATUSES, STUCK, ContactState
from dyna_jax.model.matrices import MatrixModel
from dyna_jax.model.mesh import Boundary, Mesh
from dyna_jax.model.product import Assembly, Part, PartDefinition, ProductTree, Zone
from dyna_jax.model.setup import Setup
from dyna_jax.model.stress import StressState
from dyna_jax.model.structure import Structure

__all__ = ["OPEN", "SLIDING", "STATUSES", "STUCK", "Assembly", "Boundary", "ContactState", "MatrixModel", "Mesh",
           "Part", "PartDefinition", "ProductTree", "Setup", "StressState", "Structure", "Zone"]
