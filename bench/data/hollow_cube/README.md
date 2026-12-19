# The hollow cubes of TensorMesh's elasticity benchmark

`hollow_cube_<h>.npz` for h = 0.1, 0.06, 0.05, 0.04 (1.5 MB in all): the tet4 meshes of the "3D linear elasticity"
benchmark of TensorMesh (the cube [0, 1]^3 minus (0.25, 0.75)^3, gmsh OCC, `setSize(h)` on every geometric point,
linear tetrahedra), read by the case `tm_static` and `superlu_factor` of `bench/cases.py`.

Where they come from: generated on 28/11/2026 by the audit of dyna_jax against Warp and TensorMesh,
`~/prototypes/warp_audit/tensormesh/bench_tensormesh_elasticity.py` (its README says how it
follows their script, `github.com/camlab-ethz/tensormesh-bench`, commit `c7535ab`), copied byte for byte from
`prototypes/warp_audit/tensormesh/meshes/`. The larger ones (h = 0.03 to 0.012, up to 36 MB) stay there: the
`--full` campaign reads them from `$DYNA_JAX_TM_MESHES` (that folder) and skips them without it.

Arrays: `points` [n, 3] float64, `tets` [m, 4] (gmsh order, every one positively oriented), `chara_length` (h),
`boundary_mask_tensormesh` (the clamped nodes of TensorMesh <= 0.2.0, whose inner face z = 0.75 is left free by a
bug) and `boundary_mask_full` (every node of a boundary face: the documented problem, the one the suite solves).

The problem of the suite: E = 1, nu = 0.3, rho = 1, the body force (1, 1, 1) (`Setup.gravity`), every node of
`boundary_mask_full` clamped. h = 0.2 has no free node and is not here.
