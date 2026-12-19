"""
6. Assembly: the stiffness and mass matrices
============================================

.. example-meta::
   :level: intermediate
   :domain: Finite element basics, Linear elasticity
   :features: jax.hessian, jax.jacfwd, jax.jit
   :runtime: about 30 s

The stiffness of one hexahedron computed by hand from the reference element of chapter 3 and the law of chapter 4,
equal to that of DynaJAX; then the global matrices of a block as sparse matrices: their pattern and symmetry, the
six rigid-body modes of a free body, the elimination of the supports, the consistent and lumped masses checked
against the mass of the block, the stiffness linear in the modulus, and the cost of an assembly.
"""

# %%
# Learning objectives
# -------------------
# * Compute an element stiffness :math:`\mathbf{k}_e = \sum_q w_q \det J_q\, \mathbf{B}^{\mathsf T}\mathbb{C}
#   \mathbf{B}` from a reference element and a law, and assemble element matrices into a global one.
# * Read :meth:`~dyna_jax.model.Structure.stiffness` and :meth:`~dyna_jax.model.Structure.mass`: sparse matrices
#   (:class:`~dyna_jax.linalg.SparseMatrix`) on the free degrees of freedom.
# * Check a stiffness: symmetry, rigid-body modes, positive definiteness once supported.
# * Know consistent and lumped masses, and check both against :math:`\rho V`.
# * Differentiate a matrix with respect to a named value (``jax.jacfwd``), and time an assembly.
#
# Prerequisites
# -------------
# :doc:`plot_03_shape_functions_and_quadrature` (reference elements, quadrature),
# :doc:`plot_04_materials_as_energies` (the tangent of a law) and :doc:`plot_05_boundary_conditions_and_loads`
# (supports).
#
# Physical problem
# ----------------
# A steel block, 0.2 m x 0.1 m x 0.1 m, the size of an engine mount. Every analysis of the chapters to come
# (statics, modes, dynamics) is built on two matrices: its stiffness :math:`\mathbf{K}` and its mass
# :math:`\mathbf{M}`. This chapter opens them.
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import eigsh

import dyna_jax as dj

E, nu, rho = 210e9, 0.3, 7850.0                      # steel (Pa, -, kg/m^3)

# %%
# Mathematical formulation
# ------------------------
# The strain energy of a cell is :math:`\tfrac12 \mathbf{u}_e^{\mathsf T}\mathbf{k}_e\mathbf{u}_e`, with
# :footcite:`hughes2000`
#
# .. math::
#
#    (k_e)_{ai,bk} = \sum_q w_q \det J_q\, \frac{\partial N_a}{\partial x_j}\, C_{ijkl}\,
#    \frac{\partial N_b}{\partial x_l}, \qquad
#    (m_e)_{ai,bk} = \sum_q w_q \det J_q\, \rho\, N_a N_b\, \delta_{ik},
#
# :math:`a, b` the nodes of the cell, :math:`i, k` the components, :math:`\partial N/\partial \mathbf{x} =
# \partial N/\partial \boldsymbol\xi\, J^{-1}`. **Assembly** adds each element matrix to the rows and columns of the
# global degrees of freedom of its nodes; the result is sparse (a row couples only the nodes of the cells around a
# node) and symmetric. A free body has six rigid-body motions (three translations, three rotations) that strain
# nothing: :math:`\mathbf{K}` has six zero eigenvalues. The supports remove them: the prescribed degrees of freedom
# are **eliminated**, and the stiffness on the free ones, :math:`\mathbf{K}_{ff}`, is positive definite.
#
# Model description
# -----------------
# One hex8 cell first, then the block meshed with 8 x 4 x 4 hex8 cells (the ``box_mesh`` of
# :doc:`plot_03_shape_functions_and_quadrature`), free or clamped on its face :math:`x = 0`.


def box_mesh(nx, ny, nz, lx, ly, lz):
    """A box of hex8 cells, node (i, j, k) numbered i + (nx+1) (j + (ny+1) k)."""
    x, y, z = (np.linspace(0.0, s, n + 1) for s, n in ((lx, nx), (ly, ny), (lz, nz)))
    nodes = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    nodes = nodes.transpose(2, 1, 0, 3).reshape(-1, 3)
    i, j, k = (a.ravel() for a in np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))

    def n(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    corners = [n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k),
               n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1),
               n(i, j + 1, k + 1)]
    return dj.model.Mesh(nodes, {"hex8": np.stack(corners, axis=1)})


# %%
# Step-by-step implementation
# ---------------------------
# **One element, by hand.** A distorted hexahedron (its top face sheared and lifted), its reference element
# (chapter 3) and the tangent of the isotropic law (chapter 4), then the double sum of the formula, in a few lines
# of ``einsum``.
unit = box_mesh(1, 1, 1, 0.1, 0.05, 0.05)
cell = unit.nodes[unit.cells["hex8"][0]]             # its 8 nodes, in the VTK order
cell[4:, 0] += 0.02                                  # shear the top face
cell[6, 2] += 0.01                                   # and lift one corner
hex8 = dj.elements.reference_element("hex8")


def law(G):
    return dj.elements.materials.isotropic_elastic(0.5 * (G + G.T), E, nu)


C = jax.hessian(law)(jnp.zeros((3, 3)))                         # [3, 3, 3, 3]
jacobians = np.einsum("qad,ai->qid", np.asarray(hex8.dN), cell)  # dx_i / dxi_d
gradients = np.einsum("qad,qdi->qai", np.asarray(hex8.dN), np.linalg.inv(jacobians))
volumes = np.asarray(hex8.weights) * np.linalg.det(jacobians)    # w_q det J_q
k_hand = np.einsum("q,qaj,ijkl,qbl->aibk", volumes, gradients, np.asarray(C),
                   gradients).reshape(24, 24)        # dof 3 a + i: node-major

one = dj.model.Setup(dj.model.Mesh(cell, {"hex8": np.arange(8)[None]}))
one.material("steel", E=E, nu=nu, rho=rho)
k_dynajax = np.asarray(one.build().stiffness().todense())
scale = np.abs(k_dynajax).max()
print(f"hand-written against DynaJAX: {np.abs(k_hand - k_dynajax).max() / scale:.1e}")
assert np.allclose(k_hand, k_dynajax, rtol=1e-12, atol=1e-12 * scale)  # 3.5e-16

# %%
# The degrees of freedom of DynaJAX are numbered node by node, :math:`3a + i` for component :math:`i` of node
# :math:`a`, the order of the reshape above. Without supports every dof is free, and the matrix is the element
# matrix itself.
#
# **The global matrices.** The block of 8 x 4 x 4 cells, free. :meth:`~dyna_jax.model.Structure.stiffness`
# assembles :math:`\mathbf{K}` as a :class:`~dyna_jax.linalg.SparseMatrix`: its stored entries ``values`` on a
# fixed ``pattern`` of (row, column) pairs, computed once at the build. Only the values are computed by JAX; the
# pattern is a constant.
L, B, H = 0.2, 0.1, 0.1
mesh = box_mesh(8, 4, 4, L, B, H)
face = mesh.nodes_where(lambda x, y, z: np.isclose(x, 0.0))
mesh = mesh.with_sets(node_sets={"FACE": face})
free_setup = dj.model.Setup(mesh)
free_setup.material("steel", E=E, nu=nu, rho=rho)
free_body = free_setup.build()
K = free_body.stiffness()
K_scipy = K.to_scipy().tocsr()
per_row = np.diff(K_scipy.indptr)                    # stored entries of each row
print(f"K: {K.shape[0]} x {K.shape[1]}, {K.nnz} stored entries, "
      f"{K.nnz / K.shape[0] ** 2:.2%} of a dense matrix, "
      f"{per_row.mean():.0f} per row on average, {per_row.max()} at most")
assert per_row.max() == 81
asymmetry = abs(K_scipy - K_scipy.T).max() / abs(K_scipy).max()
print(f"symmetry: |K - K^T| / |K| = {asymmetry:.1e}")
assert asymmetry < 1e-14                             # measured 9.7e-17

# %%
# An interior node couples with the 27 nodes of the 8 cells around it, 81 dofs: the rows hold at most 81 entries,
# whatever the size of the mesh. The pattern follows the numbering of the nodes: :math:`i + 9(j + 5k)` here, so a
# node couples with neighbours 1, 9 and 45 numbers away (3, 27 and 135 dofs): the bands of the spy plot below.
#
# **Rigid-body modes.** The eight smallest eigenvalues of the free stiffness, by the sparse Lanczos solver of SciPy
# shifted just below zero (a dense ``eigvalsh`` works too on this small model, but is slower): six of them are
# zero to round-off, the three translations and three rotations.
largest = eigsh(K_scipy, k=1, which="LA", return_eigenvectors=False)[0]
eigenvalues = np.sort(eigsh(K_scipy.tocsc(), k=8, sigma=-1e-3 * largest,
                            return_eigenvectors=False))
ratios = np.array2string(eigenvalues / largest, precision=2)
print("8 smallest eigenvalues / largest:", ratios)
assert np.all(np.abs(eigenvalues[:6]) < 1e-12 * largest)
assert eigenvalues[6] > 1e-4 * largest

# %%
# **Elimination of the supports.** Clamp the face :math:`x = 0`: its dofs are prescribed and leave the unknowns.
# The stiffness on the free dofs is smaller, and positive definite: the clamp removed the six rigid motions.
clamped_setup = dj.model.Setup(mesh)
clamped_setup.material("steel", E=E, nu=nu, rho=rho)
clamped_setup.displacement("clamp", nodes="FACE", x=0.0, y=0.0, z=0.0)
clamped = clamped_setup.build()
K_ff = clamped.stiffness()
dofmap = clamped.dofmap
print(f"{dofmap.n_dofs} dofs, {int(np.sum(dofmap.fixed))} prescribed, "
      f"{dofmap.n_free} free: K_ff {K_ff.shape[0]} x {K_ff.shape[1]}")
smallest = eigsh(K_ff.to_scipy().tocsc(), k=1, sigma=0.0, return_eigenvectors=False)[0]
print(f"smallest eigenvalue of K_ff: {smallest:.3e} N/m (> 0)")
assert dofmap.n_free == dofmap.n_dofs - 3 * len(mesh.node_sets["FACE"]) and smallest > 0

# %%
# **Consistent and lumped mass.** The consistent mass is the integral of :math:`\rho N_a N_b`, with the stiffness
# pattern. Its total is checked by a rigid translation :math:`\mathbf{r}` (1 on every :math:`x` dof):
# :math:`\mathbf{r}^{\mathsf T}\mathbf{M}\mathbf{r}` is the mass of the block. The lumped mass
# (``mass(lumped=True)``) is diagonal; for hex8 cells each node takes the row sum of the consistent mass,
# :math:`\rho\int N_a\,dV`.
M = free_body.mass()
M_lumped = free_body.mass(lumped=True)
r = np.zeros(K.shape[0])
r[0::3] = 1.0                                        # a unit translation along x
mass = rho * L * B * H
consistent_total = float(r @ (M.to_scipy() @ r))
lumped_total = float(np.sum(M_lumped.diagonal())) / 3
print(f"rho V = {mass:.4f} kg; consistent r^T M r = {consistent_total:.4f} kg; "
      f"lumped sum / 3 = {lumped_total:.4f} kg")
assert abs(consistent_total / mass - 1) < 1e-12 and abs(lumped_total / mass - 1) < 1e-12

# %%
# For quadratic cells the row sums of the consistent mass are negative at the corners: a row-sum lumping would
# give negative masses. DynaJAX lumps them by scaling the diagonal (Hinton, Rock and Zienkiewicz's method), which
# keeps every mass positive and the total exact:
quadratic_setup = dj.model.Setup(box_mesh(2, 1, 1, L, B, H).with_degree(2))
quadratic_setup.material("steel", E=E, nu=nu, rho=rho)
quadratic = quadratic_setup.build()
row_sums = np.asarray(quadratic.mass().todense()).sum(axis=1)
lumped_diagonal = np.asarray(quadratic.mass(lumped=True).diagonal())
print(f"hex20 row sums: smallest {row_sums.min():.3f} kg (corners), "
      f"lumped diagonal: smallest {lumped_diagonal.min():.3f} kg, "
      f"total {lumped_diagonal.sum() / 3:.4f} kg")
assert row_sums.min() < 0 < lumped_diagonal.min()
assert abs(lumped_diagonal.sum() / 3 / mass - 1) < 1e-12

# %%
# **The stiffness is linear in E.** The values of :math:`\mathbf{K}` are a JAX function of the named values, so
# ``jax.jacfwd`` differentiates them: :math:`\partial\mathbf{K}/\partial E = \mathbf{K}/E` for an isotropic
# material, and the derivative is checked entry by entry.


def stiffness_values(young):
    return free_body.stiffness({"steel.E": young}).values


dK_dE = jax.jacfwd(stiffness_values)(E)
reference = K.values / E
error = float(jnp.abs(dK_dE - reference).max() / jnp.abs(reference).max())
print(f"dK/dE against K/E: {error:.1e}")
assert error < 1e-12                                 # measured 4.4e-16

# %%
# **The cost of an assembly.** A larger block, 40 x 20 x 20 hex8 cells. As for an analysis
# (:doc:`/getting_started/first_steps/plot_03_first_gradient`), a compiled function takes the structure as an
# argument; the first call compiles, the next ones assemble. The times are those of the machine that builds this
# page.
big_mesh = box_mesh(40, 20, 20, L, B, H)
big_setup = dj.model.Setup(big_mesh)
big_setup.material("steel", E=E, nu=nu, rho=rho)
started = time.perf_counter()
big = big_setup.build()
build_time = time.perf_counter() - started
assemble = jax.jit(lambda structure, values: structure.stiffness(values).values)
times = []
for k in range(4):
    started = time.perf_counter()
    jax.block_until_ready(assemble(big, {"steel.E": E * (1 + 0.01 * k)}))
    times.append(time.perf_counter() - started)
n_cells = big_mesh.n_cells
best = min(times[1:])
print(f"{n_cells} cells, {3 * big_mesh.n_nodes} dofs: build {build_time:.2f} s "
      f"(host: numbering, pattern), first assembly {times[0]:.2f} s (compilation), "
      f"next ones {best * 1e3:.0f} ms ({n_cells / best / 1e6:.2f} million cells/s)")
assert best < times[0]

# %%
# Results and visualization
# -------------------------
# The pattern of the free stiffness of the block (one dot per stored entry), and the stiffness of one row of the
# block reshaped by node: the interior node 112 couples only with its 27 neighbours.
fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 4.6), layout="constrained")
left.spy(K_scipy, markersize=0.2, color="#0d5c7a")
left.set_title(f"Pattern of K: {K.shape[0]} dofs, {K.nnz} entries")
left.set_xlabel("column (dof)")
left.set_ylabel("row (dof)")
node = 4 + 9 * (2 + 5 * 2)                           # i, j, k = 4, 2, 2: node 112
row = np.asarray(K_scipy[3 * node].toarray()).reshape(-1, 3)    # row u_x of node 112
coupled = np.flatnonzero(np.abs(row).sum(axis=1))
right.bar(coupled, np.abs(row[coupled]).sum(axis=1) / 1e9, color="#0d5c7a")
right.set_xlabel("node")
right.set_ylabel(f"|K| of the row u_x({node}), per node (GN/m)")
right.set_title(f"Node {node} couples with {len(coupled)} nodes")
plt.show()
assert len(coupled) == 27

# %%
# Physical interpretation
# -----------------------
# The stiffness matrix is local: a node feels only its neighbours, so the matrix is sparse, and its storage and its
# assembly grow linearly with the number of cells. Its six zero eigenvalues are physics: a free body moves rigidly
# without effort, and a static problem needs supports that stop those motions. The mass has the same pattern when
# it is consistent, and is diagonal when lumped; both carry the exact mass of the body. Because every entry is a JAX
# function of the named values, a derivative of :math:`\mathbf{K}` costs one more assembly, not a finite
# difference: the chapters on derivatives build on this.
#
# Common mistakes
# ---------------
# * **Differentiating the law with respect to the nine entries of ε** in a hand-written kernel: the shear terms are
#   doubled (chapter 4). The hand-written stiffness above differentiates the energy of :math:`\operatorname{sym}
#   \mathbf{G}`.
# * **Forgetting** :math:`\det J`: the element matrix of a distorted cell is then wrong, while a unit cube still
#   passes the test.
# * **A dense matrix for a real model**: ``todense()`` is for small models and checks; a model of 100 000 dofs has
#   :math:`10^{10}` dense entries.
# * **Lumping quadratic cells by row sums**: negative masses at the corners.
#
# Exercises
# ---------
# 1. Compute the element mass by hand, :math:`\sum_q w_q \det J_q \rho N_a N_b`, and compare it with
#    ``one.build().mass()``.
# 2. Number the nodes of ``box_mesh`` along :math:`z` first: how does the spy plot change? Does the number of
#    stored entries change?
# 3. Find the six rigid-body modes as eigenvectors of the free stiffness, and check that the first three are
#    combinations of translations.
#
# Related API and theory
# ----------------------
# * :meth:`~dyna_jax.model.Structure.stiffness`, :meth:`~dyna_jax.model.Structure.mass`,
#   :class:`~dyna_jax.linalg.SparseMatrix`, :class:`~dyna_jax.assembly.DofMap`,
#   :func:`~dyna_jax.elements.reference_element`.
# * User guide: :doc:`/user_guide/assembly_and_solvers`. Theory: :doc:`/theory/finite_elements`,
#   :doc:`/theory/linear_algebra`.
# * Next chapter: :doc:`plot_07_static_analysis`, the solution of :math:`\mathbf{K}\mathbf{u} = \mathbf{f}`.
#
# References
# ----------
# Element arrays and their assembly: Hughes :footcite:`hughes2000`, Bathe :footcite:`bathe2014`; mass lumping by
# diagonal scaling: Hinton, Rock and Zienkiewicz, *Earthquake Engineering and Structural Dynamics* 4 (1976),
# cited by the docstring of :meth:`~dyna_jax.model.Structure.mass`.
#
# .. footbibliography::
