"""
Convergence in space: Lamé's cylinder and the patch test
========================================================

.. example-meta::
   :level: intermediate
   :domain: Verification, Linear elasticity
   :runtime: about 45 s

The error of the finite element solution of a thick cylinder under internal pressure, measured in the energy norm
against Lamé's closed form on four meshes of each planar cell type: the observed orders are those of the theory,
1 for the linear cells (quad4, tri3) and 2 for the quadratic ones (quad8, tri6). Then the patch test: a linear
displacement field imposed on the boundary of a distorted mesh is reproduced inside to round-off.
"""

# %%
# The problem and its closed form
# -------------------------------
# A long tube of inner radius :math:`a` and outer radius :math:`b`, under an internal pressure :math:`p`, its
# ends held axially (plane strain, :math:`\varepsilon_{zz} = 0`). Lamé's solution
# :footcite:`timoshenko1970` is the radial displacement
#
# .. math::
#
#    u_r(r) = \frac{(1+\nu)\, p\, a^2}{E\,(b^2-a^2)}\left[(1-2\nu)\, r + \frac{b^2}{r}\right],
#
# smooth but not a polynomial: no mesh represents it exactly, so the error decreases with the cell size :math:`h`
# at a rate set by the degree of the cells. The tube is modelled in axisymmetry on the rectangle
# :math:`(r, z) \in [a, b] \times [0, H]`, with :math:`u_z = 0` on both ends: the geometry is then exact
# (straight edges), and the error is that of the interpolation alone.
import time

import matplotlib.pyplot as plt
import numpy as np

import dyna_jax as dj

start_time = time.perf_counter()
a, b, H = 1.0, 2.0, 0.25                    # radii and height of the slice (m)
E, nu, p = 200e9, 0.3, 100e6                # Pa, -, Pa


def u_exact(r):
    """Lamé's radial displacement (m)."""
    return (1 + nu) * p * a**2 / (E * (b**2 - a**2)) * ((1 - 2 * nu) * r + b**2 / r)


# %%
# The error in the energy norm, from one number
# ---------------------------------------------
# The finite element solution :math:`u_h` minimizes the energy over its space. When the load is applied
# exactly, Galerkin's orthogonality gives the error in the energy norm without computing :math:`u - u_h`
# anywhere :footcite:`strang1973,hughes2000`:
#
# .. math::
#
#    \|u - u_h\|_E^2 = W - W_h, \qquad W = f(u) = p\, u_r(a)\, 2\pi a H, \qquad W_h = \mathbf{f}\cdot\mathbf{u}_h,
#
# :math:`W` the work of the pressure on the exact solution (twice its strain energy) and :math:`W_h` that on the
# computed one. The theory predicts :math:`\|u - u_h\|_E = O(h^k)` for cells of degree :math:`k`. The relative
# error is :math:`e_E = \sqrt{(W - W_h)/W}`.
W = p * u_exact(a) * 2 * np.pi * a * H


def rectangle(nr, nz, triangles):
    """quad4 (or tri3, two per quad) cells on [a, b] x [0, H], in the plane z = 0."""
    r, z = np.linspace(a, b, nr + 1), np.linspace(0.0, H, nz + 1)
    nodes = np.stack(np.meshgrid(r, z, indexing="ij"), -1).transpose(1, 0, 2)
    nodes = nodes.reshape(-1, 2)                       # node (i, j) is i + (nr + 1) j
    i, j = (k.ravel() for k in np.meshgrid(np.arange(nr), np.arange(nz), indexing="ij"))
    n = i + (nr + 1) * j
    quads = np.stack([n, n + 1, n + nr + 2, n + nr + 1], axis=1)
    if triangles:
        halves = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        return dj.model.Mesh(nodes, {"tri3": halves})
    return dj.model.Mesh(nodes, {"quad4": quads})


# %%
# The model
# ---------
# The pressure on the bore is given as its consistent nodal forces, :math:`p\, 2\pi a \int N_i\, dz` on each node
# of the bore (the trapezoidal weights on linear edges, Simpson's on quadratic ones; an axisymmetric force is the
# total over the revolution). :meth:`~dyna_jax.model.Setup.pressure` gives the same forces, checked below on the
# first quadratic mesh; computed here once on the host, they spare the compilation of
# :meth:`~dyna_jax.model.Structure.load` for each mesh. The model is linear: its static solution is one solve,
# :math:`\mathbf{K}\mathbf{u} = \mathbf{f}`, which :func:`~dyna_jax.analysis.static_analysis` would also give
# (with its Newton loop, compiled for each mesh).


def bore_weights(z, degree):
    """int N_i dz over the bore, for its nodes at the sorted heights z."""
    w = np.zeros_like(z)
    if degree == 1:
        w[:-1] += np.diff(z) / 2
        w[1:] += np.diff(z) / 2
    else:                                              # corner, middle, corner, ...
        d = z[2::2] - z[:-2:2]
        w[:-2:2] += d / 6
        w[1::2] += 4 * d / 6
        w[2::2] += d / 6
    return w


def tube(nr, cell, pressure=False):
    """The structure of the slice (nr cells across the wall, nr / 4 along z), the nodes
    of its bore and the nodal forces of the pressure [n_nodes, 2]."""
    mesh = rectangle(nr, max(1, nr // 4), cell.startswith("tri"))
    degree = 2 if cell in ("quad8", "tri6") else 1
    mesh = mesh.with_degree(degree)
    r, z = mesh.nodes[:, 0], mesh.nodes[:, 1]
    bore = np.flatnonzero(np.isclose(r, a))
    bore = bore[np.argsort(z[bore])]
    ends = np.flatnonzero(np.isclose(z, 0.0) | np.isclose(z, H))
    mesh = mesh.with_sets(node_sets={"bore": bore, "ends": ends})
    force = np.zeros((mesh.n_nodes, 2))
    force[bore, 0] = p * 2 * np.pi * a * bore_weights(z[bore], degree)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=E, nu=nu)
    setup.elements("tube", formulation="axisymmetric")
    setup.displacement("ends", nodes="ends", y=0.0)     # y is the axis z
    if pressure:
        setup.pressure("inside", facets="bore", p=p)
    else:
        setup.force("inside", nodes="bore", x=force[:, 0])    # one value per node
    return setup.build(), bore, force


def work(structure, force):
    """W_h = f . u_h, u_h the solution of K u = f on the free dofs."""
    f = structure.dofmap.restrict(force)
    u = dj.linalg.factorize(structure.stiffness()).solve(f)
    return float(f @ u), u


check, _, force = tube(4, "quad8", pressure=True)
f_hand = check.dofmap.restrict(force)
gap = float(np.abs(check.load() - f_hand).max() / np.abs(f_hand).max())
print(f"nodal forces by hand against Setup.pressure: {gap:.1e}")
assert gap < 1e-12                                   # the same consistent load

# %%
# Four meshes of each cell type
# -----------------------------
# 4, 8, 16 and 32 square cells across the wall (:math:`h` = 0.25 to 0.031 m). The relative error of the mean
# bore displacement :math:`u_r(a)` is printed too: :math:`W_h` is the work of the bore forces on it, so that on the
# quadrilaterals, whose bore displacement is uniform along :math:`z`, it equals :math:`-(W - W_h)/W` and converges
# at twice the rate, :math:`O(h^{2k})`.
sizes = [4, 8, 16, 32]
cells = {"quad4": 1, "tri3": 1, "quad8": 2, "tri6": 2}
errors = {}
print(f"{'cell':6s} {'n':>3s} {'free dofs':>9s} {'e_E':>10s} {'u_r(a) error':>13s}")
for cell in cells:
    errors[cell] = []
    for nr in sizes:
        structure, bore, force = tube(nr, cell)
        Wh, u = work(structure, force)
        e_energy = np.sqrt((W - Wh) / W)
        ur = np.asarray(structure.dofmap.expand(u))[bore, 0].mean()
        errors[cell].append(e_energy)
        print(f"{cell:6s} {nr:3d} {u.shape[0]:9d} {e_energy:10.3e} "
              f"{ur / u_exact(a) - 1:+13.3e}")

# %%
# The observed orders
# -------------------
# The slope of :math:`\log e_E` against :math:`\log h`, fitted over the three finest meshes (the coarsest, four
# cells across the wall, is not yet in the asymptotic range for the triangles), against the order of the theory,
# with a tolerance of 0.1 on the order.
h = (b - a) / np.array(sizes)
fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
for cell, k in cells.items():
    order = np.polyfit(np.log(h[1:]), np.log(errors[cell][1:]), 1)[0]
    print(f"{cell}: observed order {order:.3f}, theory {k}")
    assert abs(order - k) < 0.1
    ax.loglog(h, errors[cell], "o-", label=f"{cell}: order {order:.2f}")
for k, e0 in ((1, errors["quad4"][0]), (2, errors["quad8"][0])):
    ax.loglog(h, 0.6 * e0 * (h / h[0]) ** k, ":", color="0.5")
    ax.text(h[-1], 0.6 * e0 * (h[-1] / h[0]) ** k, f"  slope {k}", color="0.4",
            va="top", fontsize=9)
ax.set_xlabel("cell size h (m)")
ax.set_ylabel("relative error in the energy norm")
ax.set_title("Lamé's cylinder: convergence of the planar cells")
ax.legend()
plt.show()

# %%
# The patch test
# --------------
# A necessary condition of convergence :footcite:`zienkiewicz2013`: on any mesh, a displacement field that the
# cells can represent exactly, here a linear one :math:`\mathbf{u} = \mathbf{c} + \mathbf{A}\mathbf{x}`, must be
# reproduced exactly when it is imposed on the boundary, with its constant stress. The mesh mixes quad4 and tri3
# cells, its interior nodes moved at random; then the same mesh made quadratic (quad8 and tri6, straight edges).
n = 4
grid = np.linspace(0.0, 1.0, n + 1)
nodes = np.stack(np.meshgrid(grid, grid, indexing="ij"), -1).transpose(1, 0, 2)
nodes = nodes.reshape(-1, 2)
inside = (nodes > 0).all(axis=1) & (nodes < 1).all(axis=1)
nodes[inside] += np.random.default_rng(0).uniform(-0.08, 0.08, (inside.sum(), 2))
i, j = (k.ravel() for k in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
k0 = i + (n + 1) * j
quads = np.stack([k0, k0 + 1, k0 + n + 2, k0 + n + 1], axis=1)
split = i >= n // 2                                   # the right half in triangles
halves = quads[split][:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
patch = dj.model.Mesh(nodes, {"quad4": quads[~split], "tri3": halves})
A = np.array([[1.0e-3, 2.0e-3], [-0.5e-3, 1.5e-3]])
c = np.array([1e-4, -2e-4])
eps = (A + A.T) / 2
D = E / (1 - nu**2)                                   # Hooke's law in plane stress
sigma = np.zeros((3, 3))
sigma[0, 0] = D * (eps[0, 0] + nu * eps[1, 1])
sigma[1, 1] = D * (eps[1, 1] + nu * eps[0, 0])
sigma[0, 1] = sigma[1, 0] = E / (1 + nu) * eps[0, 1]

for degree in (1, 2):
    mesh = patch.with_degree(degree)
    x = mesh.nodes[:, :2]
    exact = c + x @ A.T
    edge = np.flatnonzero((np.isclose(x, 0.0) | np.isclose(x, 1.0)).any(axis=1))
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=E, nu=nu)
    setup.elements("patch", formulation="plane_stress", thickness=0.01)
    setup.displacement("edge", nodes=edge, x=exact[:, 0], y=exact[:, 1])
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    u_gap = np.abs(np.asarray(result.displacement) - exact).max() / np.abs(exact).max()
    state = structure.stress_state(result.displacement)
    s_gap = max(float(np.abs(np.asarray(s) - sigma).max()) for s in state.point_stress)
    s_gap /= np.abs(sigma).max()
    print(f"{'/'.join(mesh.cells)}: {mesh.n_nodes - edge.size} interior nodes, "
          f"displacement gap {u_gap:.1e}, stress gap at the points {s_gap:.1e}")
    assert u_gap < 1e-12 and s_gap < 1e-10            # exact up to round-off

print(f"run time of this script: {time.perf_counter() - start_time:.0f} s")

# %%
# What this verifies, and what it does not
# ----------------------------------------
# The planar cells of DynaJAX converge at the optimal rates of their degree, in axisymmetry, and pass the patch
# test on distorted mixed meshes in plane stress. The tests of the repository extend these checks to the solid
# cells (patch tests of hex8, tet4, hex20, tet10 on distorted and curved cells; Timoshenko's cantilever; B-bar on
# Lamé's tube up to :math:`\nu = 0.49999`) and to the shells (MacNeal and Harder's patch tests): see
# :doc:`/verification/verification`. The NAFEMS benchmarks there check the same elements on published
# problems with curved boundaries and stress concentrations, where the error also comes from the geometry.
#
# .. footbibliography::
