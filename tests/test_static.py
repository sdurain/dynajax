"""Static analysis: exact uniaxial bar, exact derivatives with respect to Young's modulus."""
import jax
import jax.numpy as jnp
import numpy as np

import dyna_jax as dj
from box import box
from helpers import STEEL, clamped_beam, directional_fd


def test_uniaxial_bar_is_exact():
    """Constant stress state: hex8 reproduces u = F L / (E A) and the Poisson contraction exactly.

    Rollers on x = 0 (u_x = 0 on the face, u_y = 0 on y = 0, u_z = 0 on z = 0) let the section contract.
    """
    L, a, F = 2.0, 0.1, 1.0e4
    mesh = box(4, 1, 1, L, a, a)
    x0, s = mesh.node_sets["x0"], mesh.node_sets
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("rollers_x", nodes="x0", x=0.0)
    setup.displacement("rollers_y", nodes=np.intersect1d(x0, s["y0"]), y=0.0)
    setup.displacement("rollers_z", nodes=np.intersect1d(x0, s["z0"]), z=0.0)
    setup.force("pull", nodes="x1", x=F, total=True)
    structure = setup.build()
    u = structure.dofmap.expand(dj.linalg.factorize(structure.stiffness()).solve(structure.load()))
    strain = F / (STEEL["E"] * a * a)
    np.testing.assert_allclose(u[s["x1"], 0], strain * L, rtol=1e-10)              # exact up to round-off
    np.testing.assert_allclose(u[s["y1"], 1], -STEEL["nu"] * strain * a, rtol=1e-10)


def test_derivatives_with_respect_to_young_modulus_are_exact():
    """u is proportional to 1/E: du/dE = -u/E, and the per-cell gradient sums to it (Euler's identity)."""
    mesh, structure = clamped_beam()
    f = structure.load()
    tip = structure.dofmap.free_dofs(mesh.node_sets["x1"][:1], "z")[0]

    def tip_deflection(values):
        return dj.linalg.factorize(structure.stiffness(values)).solve(f)[tip]

    E = {"steel.E": STEEL["E"]}
    u = float(tip_deflection(E))
    np.testing.assert_allclose(float(jax.grad(tip_deflection)(E)["steel.E"]), -u / STEEL["E"], rtol=1e-11)

    field = {"steel.E": jnp.full(structure.n_cells, STEEL["E"])}
    grad = jax.jit(jax.grad(tip_deflection))(field)["steel.E"]
    np.testing.assert_allclose(float(jnp.sum(grad * field["steel.E"])), -u, rtol=1e-11)

    direction = {"steel.E": jnp.asarray(np.random.default_rng(0).standard_normal(structure.n_cells)) * 1e9}
    exact = float(jnp.vdot(grad, direction["steel.E"]))
    np.testing.assert_allclose(exact, directional_fd(tip_deflection, field, direction, 1e-2), rtol=1e-6)
