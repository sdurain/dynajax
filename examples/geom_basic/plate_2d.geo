// Rectangular plate in 2D elements (4-node quadrangles), SI units (m).
// Plane (x, y), [0, Lx] x [0, Ly]. Mesh: gmsh plate_2d.geo -2 -format msh41 -o plate_2d.msh
//
// Components (physical groups):
//   plate         (2D) : all the quadrangles
//   left_edge     (1D) : x = 0  (clamp)
//   right_edge    (1D) : x = Lx (distributed load)
//   bottom_edge   (1D) : y = 0
//   top_edge      (1D) : y = Ly
//   corner        (0D) : node (Lx, Ly) (point load, sensor)
// Reading: dyna_jax.exchange.read_deck("plate_2d.msh", units="m", skip_elements={"line"});
// without skip_elements, the edges also become bar2 elements.

Lx = 1.0;    // length
Ly = 0.5;    // width
Nx = 20;     // elements along x
Ny = 10;     // elements along y

Point(1) = {0, 0, 0};
Point(2) = {Lx, 0, 0};
Point(3) = {Lx, Ly, 0};
Point(4) = {0, Ly, 0};
Line(1) = {1, 2};   // bottom
Line(2) = {2, 3};   // right
Line(3) = {3, 4};   // top
Line(4) = {4, 1};   // left
Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

Transfinite Curve {1, 3} = Nx + 1;
Transfinite Curve {2, 4} = Ny + 1;
Transfinite Surface {1};
Recombine Surface {1};

Physical Surface("plate") = {1};
Physical Curve("bottom_edge") = {1};
Physical Curve("right_edge") = {2};
Physical Curve("top_edge") = {3};
Physical Curve("left_edge") = {4};
Physical Point("corner") = {3};

Mesh.ElementOrder = 1;
