# The meshes of the advanced cases

Two gmsh meshes (MSH 2.2, ASCII, SI units: read with `dj.exchange.read_deck(path, units="m")`), read by the
notebooks of `../usecase/`. They have no `.geo`: they are meshes of other sources written as gmsh files, the same
nodes, hex8 cells (in the same order) and sets as their source, the structures built from them equal bit for bit
(K, M, the contact pairs, the static solution; 18/12/2026).

| File | Notebook | Source | Size |
|---|---|---|---|
| `sadet_brake_coarse.msh` | `CEA_homotopique.ipynb` | the coarse brake of Sadet et al. (MSSP 153, 2021), an Abaqus deck | 1 584 nodes, 852 hex8 |
| `pin_disc.msh` | `CEA_temporal_comparaison.ipynb` | the pin-on-disc bench of the author's PhD thesis, an ANSYS deck | 119 186 nodes, 97 872 hex8 |

Physical groups: of dimension 3 the element sets (their node sets follow: the nodes of their cells), of dimension 0
the node sets (one point cell per node).

* The brake: `DISC`, `PAD_IN`, `PAD_OUT` and their `.plate`, `.lining` (cells); `DISC.inner`, `DISC.outer`,
  `DISC.z0`, `DISC.z1`, `PAD_IN.face`, `PAD_IN.back`, `PAD_OUT.face`, `PAD_OUT.back` (nodes); also
  `PLATE`, `LINING` (cells), `HUB`, `GUIDE`, `BACK`, `CONTACT_IN`, `TARGET_IN`, `CONTACT_OUT`, `TARGET_OUT` (nodes).
  `GROUND` (nodes): the nodes of the pad backs, each holding a spring to the ground; a point cell of gmsh is not an
  element, so the notebook adds the springs: `mesh.with_cells("spring1", ground[:, None], element_set="GROUND")`.
* The pin-disc: `DISC`, `LAME` (the blade), `MASS`, `PATIN` (the pad) (cells); `CL_DISC` (the hub), `BC_ENTRE`,
  `BC_SORTI` (the ends of the blade), `CONTACTNODE` (the pad face), `TARGETNODE` (the disc track), `FOUCAULT` (three
  nodes, a set of the deck) (nodes).
