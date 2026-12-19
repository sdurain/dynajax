// Beam in 3D elements (8-node hexahedra), SI units (m).
// Cross-section b x h, axis x: [0, L] x [0, b] x [0, h].
// Mesh: gmsh beam_3d.geo -3 -format msh41 -o beam_3d.msh
//
// Components (physical groups):
//   beam          (3D) : all the hexahedra
//   clamp         (2D) : face x = 0
//   tip           (2D) : face x = L (tip load)
//   top           (2D) : face z = h (pressure)
//   bottom        (2D) : face z = 0
//   sensor        (0D) : node (L, b, h)
// Reading: dyna_jax.exchange.read_deck("beam_3d.msh", units="m"); the faces become
// node_sets and surfaces (element, face), not elements.

L = 1.0;     // length
b = 0.1;     // width (y)
h = 0.1;     // height (z)
Nx = 40;     // elements along x
Ny = 4;      // elements along y
Nz = 4;      // elements along z

Point(1) = {0, 0, 0};
Point(2) = {0, b, 0};
Point(3) = {0, b, h};
Point(4) = {0, 0, h};
Line(1) = {1, 2};   // z = 0
Line(2) = {2, 3};   // y = b
Line(3) = {3, 4};   // z = h
Line(4) = {4, 1};   // y = 0
Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};
Transfinite Curve {1, 3} = Ny + 1;
Transfinite Curve {2, 4} = Nz + 1;
Transfinite Surface {1};
Recombine Surface {1};

// Extrusion of the section x = 0: out[0] face x = L, out[1] volume, then one side face per
// line of the section, in the order 1 to 4: out[2] z = 0, out[3] y = b, out[4] z = h, out[5] y = 0.
out[] = Extrude {L, 0, 0} { Surface{1}; Layers{Nx}; Recombine; };
p[] = Point In BoundingBox {L - 1e-9, b - 1e-9, h - 1e-9, L + 1e-9, b + 1e-9, h + 1e-9};

Physical Volume("beam") = {out[1]};
Physical Surface("clamp") = {1};
Physical Surface("tip") = {out[0]};
Physical Surface("bottom") = {out[2]};
Physical Surface("top") = {out[4]};
Physical Point("sensor") = {p[0]};

Mesh.ElementOrder = 1;
