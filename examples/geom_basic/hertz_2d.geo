// Quarter cylinder resting on a plane (Hertz contact), 2D elements (4-node quadrangles),
// SI units (m). Center at the origin, x >= 0, y <= 0: the cylinder touches the plane
// y = -R at (0, -R). Mesh: gmsh hertz_2d.geo -2 -format msh41 -o hertz_2d.msh
//
// Components (physical groups):
//   disc      (2D) : all the quadrangles
//   arc       (1D) : the quarter circle (slave surface of the contact)
//   axis      (1D) : x = 0 (symmetry)
//   top       (1D) : y = 0 (cut where the indentation is imposed)
//   contact   (0D) : node (0, -R), the first point to touch
// Reading: dyna_jax.exchange.read_deck("hertz_2d.msh", units="m", skip_elements={"line"});
// without skip_elements, the edges also become bar2 elements.

R = 0.01;          // radius
b = 0.05 * R;      // target contact half-width
h = b / 10;        // element size in the contact zone
FIN = 1.5 * b;     // length of the fine zone, from the contact point
H = R / 8;         // element size far from the contact

Point(1) = {0, 0, 0};
Point(2) = {0, -R, 0};
Point(3) = {R, 0, 0};
Line(1) = {1, 2};          // axis x = 0
Circle(2) = {2, 1, 3};     // arc
Line(3) = {3, 1};          // top y = 0
Curve Loop(1) = {1, 2, 3};
Plane Surface(1) = {1};

// size h up to FIN from the contact point, then growth up to H (the field gives
// 2 h and 2 H: the final subdivision splits each element into four)
Field[1] = Distance;
Field[1].PointsList = {2};
Field[2] = Threshold;
Field[2].InField = 1;
Field[2].SizeMin = 2 * h;
Field[2].SizeMax = 2 * H;
Field[2].DistMin = FIN;
Field[2].DistMax = R / 2;
Background Field = 2;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;

Recombine Surface {1};
Mesh.Algorithm = 8;                 // frontal-Delaunay for quadrangles
Mesh.RecombinationAlgorithm = 1;
Mesh.SubdivisionAlgorithm = 1;      // quadrangles only

Physical Surface("disc") = {1};
Physical Curve("arc") = {2};
Physical Curve("axis") = {1};
Physical Curve("top") = {3};
Physical Point("contact") = {2};

Mesh.ElementOrder = 1;
