# Verification: does DynaJAX solve its equations right?

Verification compares DynaJAX with what is known independently of it: published benchmarks, closed forms, other
codes fed the same model, and the properties that a discretization must have. Four sources of evidence are
gathered here: the verification suite (`python -m verification`), the closed-form checks of the test suite, the
comparisons with other codes, and the orders of convergence computed at each build of this site.

## The verification suite

`verification/` is a package beside the library that uses the public API only. Its registry (`verification/registry.py`)
holds **cases**, each with its references (a value, a unit, a source) and its **levels** (meshes), each level with
a tolerance per verified quantity and the gap measured when the tolerance was set. A quantity without a tolerance is
*reported*, not verified: the report shows it, with the reason of its gap. The gap is
$\text{value}/\text{reference} - 1$, or $\text{value} - \text{reference}$ when the reference is zero (a rigid-body
frequency, the difference of two matrices).

| Tier | Run by |
|---|---|
| `fast` | `tools/check.sh` (one test per level, `tests/test_verification.py`) and `python -m verification` |
| `slow` | `tools/check.sh --full` and `python -m verification` |
| `report` | `python -m verification` only: never by the tests, never by the build of this site |

The meshes are DynaJAX's own (`meshes/benchmarks.py`, `meshes/box.py`, `meshes/disc.py`): only the published values
of the benchmarks are quoted, with their source {footcite}`nafems1990tnsb,nafems1987r0015,nafems1989r0016`
{footcite}`konter2006,srinivas1970,johnson1985`.

### The run quoted on this page

```text
python -m verification --tier all         (all the tiers; JAX_PLATFORMS=cpu)
15 December 2026, one workstation (2 x Intel Xeon Gold 5215, 40 threads, 1 TB), on the CPU
the library as of that day; jax 0.11.2
the machine shared: load average 13 to 17 during the run
exit status 0, 1161 s of wall time, a maximum resident set of 20 777 392 kB (GNU time; the pin-disc)
```

It gave **175 quantities: 152 verified and within their tolerance, 23 reported, none failed**, from the 21 cases of
the registry that have a run; 4 more cases are covered by named tests (below) and one is not comparable yet. Run
again on 16 December 2026, after the nonlinear mechanics (plasticity, hyperelasticity, large deformations) was
removed from the library (996 s), it gave the same quantities
and verdicts, and values equal to those of the tables within 2.2e-9 relative. The
"time" of a level is the wall time of its run, compilation included, on that shared machine: an indication, not a
benchmark. The tables below give, for each level, the verified quantity of largest gap (the full report lists every
quantity, every frequency of a modal case).

### Solids, membranes, transient and contact

| Case | Level (tier) | Verified / reported | Largest verified gap: quantity, reference, DynaJAX | Gap | Tolerance | Time |
|---|---|---|---|---|---|---|
| `nafems-le1` elliptic membrane, plane stress, quad8 | 12x8 (fast) | 1 / 0 | $\sigma_{yy}$ at D: 92.7 MPa, 92.6236 | -8.24e-04 | 0.002 | 2.8 s |
| | 48x32 (slow) | 1 / 0 | $\sigma_{yy}$ at D: 92.7 MPa, 92.7383 | +4.13e-04 | 0.001 | 2.9 s |
| `nafems-le10` thick elliptic plate, hex20 | 12x8x4 (fast) | 1 / 0 | $\sigma_{yy}$ at D: -5.38 MPa, -5.50544 | +2.33e-02 | 0.03 | 2.9 s |
| | 36x24x8 (slow) | 1 / 0 | $\sigma_{yy}$ at D: -5.38 MPa, -5.40894 | +5.38e-03 | 0.01 | 12.2 s |
| | 48x32x8 (report) | 1 / 0 | $\sigma_{yy}$ at D: -5.38 MPa, -5.39786 | +3.32e-03 | 0.005 | 21.2 s |
| `nafems-fv32` tapered membrane, 6 frequencies | 16x8 (fast) | 6 / 0 | f2: 130.03 Hz, 130.034 | +3.34e-05 | 0.0002 | 2.6 s |
| `nafems-fv41` free thin cylinder, axisymmetric | 4x40 (fast) | 6 / 0 | f4: 397.72 Hz, 397.837 | +2.93e-04 | 0.001 | 2.3 s |
| `nafems-fv52` free square plate on its bottom edges | 8x8x2 (fast) | 4 / 6 | mode 8: 193.59 Hz, 193.615 | +1.31e-04 | 0.0005 | 2.4 s |
| | 12x12x3 (slow) | 4 / 6 | mode 8: 193.59 Hz, 193.596 | +3.04e-05 | 0.0002 | 2.8 s |
| `plate-3d-simply-supported`, 13 frequencies against the exact 3D values | 8x8x2 (fast) | 13 / 0 | f7 = f8: 205.865 Hz, 207.373 | +7.33e-03 | 0.01 | 2.5 s |
| | 12x12x3 (slow) | 13 / 0 | f7 = f8: 205.865 Hz, 206.178 | +1.52e-03 | 0.002 | 3.2 s |
| `nafems-21t` suddenly loaded damped plate | coarse (fast) | 1 / 3 | history against the exact modal superposition | +1.74e-03 | 0.005 | 10.0 s |
| | 8x8x2 (slow) | 4 / 0 | instant of the peak: 0.0108 s, 0.0106192 | -1.67e-02 | 0.03 | 16.9 s |
| `nafems-r0094-roller` Hertz, elastic roller on an elastic block | h = b/10 (slow) | 5 / 0 | $p_0$: 3585 MPa, 3595.42 | +2.91e-03 | 0.01 | 13.5 s |

On the 8x8x2 level of 21T the peak is 4.567 mm against 4.524 mm (+9.5e-3, tolerance 0.02) and the static deflection
2.3177 mm against 2.333 mm (-6.6e-3, tolerance 0.015). The roller reaches the load of the benchmark to 3.1e-13, and
its half-width is 6.19725 mm against 6.21 mm (-2.1e-3); the closed form of Hertz from the same data gives 6.21463 mm
and 3585.36 MPa (+7.5e-4 and +1.0e-4 of the published values).

**Reported, not verified, and why** (the notes of the report):

* LE1 on the same 12x8 mesh in quad4 (91.7106 MPa, -1.07e-2) and in tri6 (88.6968 MPa, -4.32e-2), beside the
  verified quad8; as for every case, the stress at a node is the mean of the values extrapolated from the cells
  around it (`Structure.stress_state`).
* FV32 on 32x16 cells (a report level without tolerance): gaps from -4.4e-4 to -5.1e-5, where the 16x8 level is
  within 3.4e-5.
* The bending modes of FV52 (modes 4 to 7, 9 and 10): with $u_z = 0$ on the four bottom edges only, the 3D model
  converges to 43.4 Hz for the first bending mode, 5.4 % under the published 45.897 Hz, which assumes the support
  of plate theory (the kinematics of the mid-plane). The case `plate-3d-simply-supported` realizes that support
  with the supports of Navier and verifies the bending against the exact frequencies of 3D elasticity
  {footcite}`srinivas1970`: 45.976 Hz against 45.971 Hz on 12x12x3 cells. The in-plane mode 8 does not depend on
  the support and is verified.
* The peak, its instant and the static deflection of 21T on its coarse level: only the history against the exact
  modal superposition of the same semi-discrete model is verified there.

### Shells

| Case | Level (tier) | Verified / reported | Largest verified gap: quantity, reference, DynaJAX | Gap | Tolerance | Time |
|---|---|---|---|---|---|---|
| `nafems-fv12-shells` free thin square plate | 16x16 quad4 (fast) | 7 / 0 | f9: 7.416 Hz, 7.52221 | +1.43e-02 | 0.02 | 2.7 s |
| | 32x32 tri3 (slow) | 7 / 0 | f7: 4.233 Hz, 4.1834 | -1.17e-02 | 0.015 | 2.2 s |
| `nafems-fv13-shells` simply supported thin plate | 32x32 quad4 (fast) | 6 / 0 | f6: 11.884 Hz, 11.9937 | +9.23e-03 | 0.01 | 2.5 s |
| | 48x48 tri3 (slow) | 6 / 0 | f6: 11.884 Hz, 11.9219 | +3.19e-03 | 0.005 | 2.2 s |
| `nafems-fv16-shells` cantilevered thin plate | 16x16 quad4 (fast) | 6 / 0 | f1: 0.421 Hz, 0.418238 | -6.56e-03 | 0.01 | 2.6 s |
| | 32x32 tri3 (slow) | 6 / 0 | f4: 3.306 Hz, 3.27534 | -9.27e-03 | 0.01 | 2.2 s |
| `nafems-fv15-shells` clamped rhombic plate | 8x8 quad8 (fast) | 6 / 0 | f5: 24.009 Hz, 24.5023 | +2.05e-02 | 0.025 | 2.9 s |
| | 16x16 tri6 (slow) | 6 / 0 | f5: 24.009 Hz, 23.6766 | -1.38e-02 | 0.02 | 3.2 s |
| `nafems-le3-shells` hemisphere under point loads | 16x16 quad4 (fast) | 1 / 0 | $u_x$ at A: 0.185 m, 0.184444 | -3.01e-03 | 0.01 | 2.2 s |
| | 32x32 tri3 (slow) | 1 / 0 | $u_x$ at A: 0.185 m, 0.184986 | -7.50e-05 | 0.005 | 2.6 s |
| | 4x4 quad8 (fast) | 1 / 0 | $u_x$ at A: 0.185 m, 0.182755 | -1.21e-02 | 0.015 | 3.0 s |
| | 8x8 quad8 (slow) | 1 / 0 | $u_x$ at A: 0.185 m, 0.184817 | -9.88e-04 | 0.002 | 3.0 s |
| | 8x8 tri6 (slow) | 1 / 0 | $u_x$ at A: 0.185 m, 0.184486 | -2.78e-03 | 0.005 | 3.3 s |
| `nafems-le2-shells` cylindrical patch, moment then pressure | 2x2 quad8 (fast) | 2 / 0 | $\sigma_{\theta\theta}$ (moment): 60 MPa, 59.0366 | -1.61e-02 | 0.02 | 8.1 s |
| | 4x4 tri6 (slow) | 2 / 0 | $\sigma_{\theta\theta}$ (moment): 60 MPa, 59.8072 | -3.21e-03 | 0.01 | 8.9 s |
| `nafems-le5-shells` Z-section under a torque | 2x2 quad8 (fast) | 1 / 0 | $\sigma_{xx}$ at A: -108 MPa, -110.233 | +2.07e-02 | 0.03 | 7.1 s |
| | 4x4 tri6 (slow) | 1 / 0 | $\sigma_{xx}$ at A: -108 MPa, -110.842 | +2.63e-02 | 0.03 | 8.0 s |
| `nafems-le6-shells` skew plate under pressure | 32x32 quad4 (fast) | 1 / 0 | $\sigma_1$ at E: 0.802 MPa, 0.787810 | -1.77e-02 | 0.03 | 4.3 s |
| | 48x48 quad4 (slow) | 1 / 0 | $\sigma_1$ at E: 0.802 MPa, 0.800934 | -1.33e-03 | 0.005 | 4.5 s |

The notes of the report explain the larger gaps: the converged values of FV12 are those of the thin plate in the
literature, 1 % under the published one; LE5 is the theory of Vlasov of a thin open section (-107.9 MPa), and the
converged shell values are 2.5 % above it; LE6 converges slowly, its moment singular at the obtuse corners; FV15
converges to 0.2 to 1.4 % under the published values.

## Comparisons with other codes

The same model run by another code is a strong verification: the two codes share nothing but the input. It is
still a comparison of computations, not of measurements (see {doc}`validation`). The other codes are ANSYS, Abaqus,
SciPy, TensorMesh, JAX-FEM, hytwin_solver (the author's earlier PyTorch finite-element solver) and the code of the
pin-disc friction bench of the author's PhD thesis.

### In the registry (`python -m verification --kind cross-code`, same run of 15 December 2026)

| Case | Compared | Gap (tolerance) | Time |
|---|---|---|---|
| `ansys-pindisc-mass` (slow) | M of the four bodies of the pin-disc, 357 558 dofs, against the matrix exported by ANSYS: Frobenius norm of the difference, largest entry; the total mass 4.3215 kg | 1.8e-13, 1.3e-13; -2.0e-13 (1e-12) | 18.1 s |
| `ansys-pindisc-stiffness` (slow) | K (mean dilatation hex8, orthotropic pad): every dof; the rows of the disc, blade, mass; of the pad; of the 609 blade-pad and 693 blade-mass interface nodes | 2.7e-13; 1.1e-13, 8.8e-14, 9.6e-14; 1.9e-10 (1e-9: the shear moduli of the pad are written on 9 digits in the deck); 3.8e-12, 9.7e-14 | 19.4 s |
| `ansys-pindisc-pressing-load` (slow) | the load of the held pin-disc, $-\mathbf K_{fp}\mathbf u_p$, against the F of ANSYS | 2.9e-14 (1e-10) | 17.2 s |
| `ansys-pindisc-modes` (report) | ten frequencies of the held pin-disc (337 074 free dofs) against SciPy's shift-invert Lanczos on the matrices of ANSYS; $f_1$ against the thesis | 5.6e-10 (1e-8); 760.621 Hz against 760.62 Hz, +1.9e-6 (1e-5) | 914.2 s |
| `hytwin-bracket` (fast) | the bracket of `meshes/bracket.py` (160 hex20, 3 240 free dofs) against hytwin_solver: K X, M X; ten frequencies; the static displacement under 10 N a node | 3.4e-15, 2.2e-15 (1e-12); 2.6e-10 at most (1e-9); 4.7e-10 (2e-9) | 4.8 s |

The ANSYS cases need `HYTWIN_PINDISC` (the deck and the exported matrices of the thesis bench, outside the
repository); `ansys-pindisc-modes`, of the report tier, is never run by the tests nor by the build of this site.

### Covered by named tests

| Case | Compared | Test | Figure of its test |
|---|---|---|---|
| `hytwin-box` | a cantilever 6x2x3 in hex8, tet4, hex20, tet10 against hytwin_solver: K, M, frequencies, deflection | `tests/test_oracle_hytwin.py::test_stiffness_and_mass_match_hytwin`, `::test_frequencies_and_static_deflection_match_hytwin` | K and M to 1e-12, six frequencies to 1e-9, static deflection to 1e-10 |
| `hytwin-ex3-free` | the free bolted specimen of Studer and Taras (Abaqus deck, 5 288 tet10) against hytwin_solver | `tests/test_mesh_from_deck.py::test_ex3_free_specimen_matches_hytwin` | 1e-9 on the elastic frequencies |
| `ansys-pindisc-disc` | the disc of the pin-disc against ANSYS: K in mean dilatation, ten clamped frequencies | `tests/test_bbar.py::test_the_disc_of_the_pin_disc_against_ansys` | K 1.1e-13 (Frobenius), 4.6e-13 (entry); frequencies 7.5e-12; full integration 20 % off in K |
| `ansys-pindisc-bodies` | blade, mass and pad against ANSYS, rows of the nodes of one body | `tests/test_orthotropic.py::test_the_blade_the_pad_and_the_mass_of_the_pin_disc_against_ansys` | blade and mass 1e-12, pad 1e-9 |

### Outside the registry

* **Abaqus, a bolted specimen** (P. Studer and A. Taras, ETH Zurich; the simulated force-displacement curves
  shipped with the article's data, `HYTWIN_USECASES`): the elastic slope of SB_10_15 between 8.5 and 26.7 kN is 203.2
  kN/mm against 184.2 kN/mm in Abaqus, +10.3 %, a gap attributed
  to the faceted hole, the penalty of Abaqus and the material law of
  its model (measured on 4 December 2026; slow test
  `tests/test_contact_3d.py::test_ex3_the_bolt_of_a_bearing_specimen_against_abaqus`). The registry still lists this
  case as "not comparable yet", with an outdated reason ("no rigid bolt"): `Setup.rigid(..., shape="cylinder")` now
  models the bolt, and the comparison lives in that test.
* **The code of the thesis on the pin-disc** (the author's Python/SciPy code; its outputs under
  `HYTWIN_PINDISC_REFERENCE`): the 50 lowest frequencies of the reduced model of 1 379 dofs to 5.6e-10 and the static
  pressing to 6e-12 (30 November 2026); the complex eigenvalue analysis of one operating point of the thesis on
  the full basis, 12 eigenvalues within 1.3e-10 (`bench/results/cea_pindisc.json`); the squeal transient of another
  operating point, at a pressing force of 202.07 N, against the thesis transient within tolerances fixed before the
  run.
* **TensorMesh and JAX-FEM**, the compliance of a SIMP topology optimization (60 x 30 quad4, 51 MMA iterations):
  83.807 against 83.755 (TensorMesh run on the same machine), 83.75 and 84.03 published (`bench/bench_topology.py`,
  30 November 2026); the two designs differ on 4 cells of 1 800.

## Closed forms in the tests

The tests of `tests/` hold most of the verification: each docstring states the tolerance asserted and the figure
measured when it was written (on the CPU of the workstation above, between 14 November and 15 December 2026).
`tools/check.sh` runs the fast ones, `--full` the slow ones (marked `slow`) and those on real data. A selection, by
subject:

| Subject | Test | Tolerance; measured |
|---|---|---|
| Patch test, hex8, tet4, mixed; hex20, tet10 with curved edges | `tests/test_elements.py::test_patch_test_linear_field_gives_zero_interior_forces` | round-off |
| Patch tests of MacNeal and Harder, shells | `tests/test_shells.py::test_the_patch_tests_of_macneal_and_harder` | 1e-10; 4.1e-12 |
| Quadrature: the tet10 rule exact to degree 5 | `tests/test_elements.py::test_tet10_rule_is_exact_to_degree_5_with_positive_weights` | 1e-13 |
| Lamé's thick cylinder, quad8 in plane strain and in axisymmetry | `tests/test_planar.py::test_lame_thick_cylinder_under_imposed_displacements` | 1e-4; 2e-5 and 7e-6 |
| Lamé's tube as $\nu \to 1/2$, mean dilatation (B-bar) hex8 | `tests/test_bbar.py::test_the_volumetric_locking_is_lifted_as_nu_tends_to_one_half` | 0.983 to 0.996 of the exact displacement whatever $\nu$; full integration 0.059 at 0.4999 |
| Timoshenko's cantilever, plane stress | `tests/test_planar.py::test_plane_stress_cantilever_against_timoshenko` | 1.5 %; quad8 and tri6 at 0.9906 then 0.9966 of it |
| Reduced integration against Timoshenko | `tests/test_reduced_integration.py::test_a_coarse_cantilever_in_bending_is_closer_to_the_beam_theory_in_reduced` | 0.965 to 0.984 (hex20), 0.984 to 0.993 (quad8) |
| Euler-Bernoulli frequencies of a beam cantilever | `tests/test_beams_trusses.py::test_the_frequencies_of_a_cantilever_of_euler_bernoulli` | 0.1 %; 4.8e-6, 3.2e-5, 6.4e-5 |
| Hertz in 2D: cylinder, disc, sphere; 4 cell types | `tests/test_hertz.py::test_half_width_and_peak_pressure_against_hertz` | $b$ and $a$ within 0.5 % |
| Cattaneo and Mindlin's stick zone, augmented Lagrangian | `tests/test_contact_augmented.py::test_cattaneo_mindlin_with_the_augmented_lagrangian` | 5 %; -0.35 % to -2.09 % |
| Generalized-alpha against Chung and Hulbert's recurrence | `tests/test_schemes.py::test_generalized_alpha_is_chung_and_hulbert_and_damps_to_rho_inf` | 1e-12; 6.1e-16; $\rho_\infty$ within 2e-4 at $\omega h = 10^6$ |
| The period error and the energy of the trapezoidal rule | `tests/test_schemes.py::test_the_trapezoidal_rule_at_rho_one_its_period_error_and_its_energy` | 1e-12 over 2000 steps; 1.3e-13 |
| The critical step of central differences | `tests/test_schemes.py::test_central_differences_stable_below_their_critical_step_and_divergent_above` | bounded at 0.99 of it, divergent at 1.01 |

The other tests check their figures the same way (contact on quadratic faces, large sliding, Lagrange multipliers,
the readers, the design of experiments, the viewer), each docstring with its tolerance and its measured figure.

## Orders of convergence, computed at each build

Two scripts measure orders of convergence when this site is built, and assert them:

* {doc}`/verification/checks/plot_01_spatial_convergence`: the error in the energy norm of Lamé's cylinder on four
  meshes of quad4, tri3, quad8 and tri6 cells, of order 1 and 2 as the theory says {footcite}`strang1973`, and the
  patch test of distorted mixed meshes.
* {doc}`/verification/checks/plot_02_temporal_convergence`: the steps of generalized-alpha equal the recurrence of
  its amplification matrix {footcite}`chung1993` to round-off, its spectral radius and numerical damping as
  functions of $\omega h$ and $\rho_\infty$, and the order 2 in time of generalized-alpha and central differences on a
  cantilever.

The derivatives have their own page, {doc}`gradients`.

```{footbibliography}
```
