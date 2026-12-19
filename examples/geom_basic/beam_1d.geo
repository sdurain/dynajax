// Straight beam in 1D elements (2-node segments), SI units (m).
// Axis x, from x = 0 to x = L. Mesh: gmsh beam_1d.geo -1 -format msh41 -o beam_1d.msh
//
// Components (physical groups):
//   beam          (1D) : all the segments
//   clamp         (0D) : node x = 0
//   middle        (0D) : node x = L/2 (sensor, point load)
//   tip           (0D) : node x = L (tip load)
// Reading: dyna_jax.exchange.read_deck("beam_1d.msh", units="m"); segments -> bar2.

L = 1.0;     // length
N = 20;      // number of elements (even, to have a node at the middle)

Point(1) = {0, 0, 0};
Point(2) = {L / 2, 0, 0};
Point(3) = {L, 0, 0};
Line(1) = {1, 2};
Line(2) = {2, 3};
Transfinite Curve {1, 2} = N / 2 + 1;

Physical Curve("beam") = {1, 2};
Physical Point("clamp") = {1};
Physical Point("middle") = {2};
Physical Point("tip") = {3};

Mesh.ElementOrder = 1;
