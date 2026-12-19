"""Penalty contact (`model.Setup.rigid`, `model.Setup.contact`, `Structure.contact_state`) and its equilibrium by
`analysis.static_analysis`: the exact cases, the deformable master, the pairing, the derivatives.

The references are independent of the solver: the uniform compression of a block (uniaxial stress, which
every planar element represents exactly, with the consistent weights of the contact), its closed-form
pressure and penetration q = p / kappa, the balance of forces, the homogeneity of the penalty problem in E
and in the size of the model (exact identities), finite differences.
"""
import logging

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

import dyna_jax as dj
from box import rectangle
from dyna_jax.analysis import static
from dyna_jax.model import Mesh
from helpers import stack

#: on the CPU (the factorization) also with DYNA_JAX_GPU=1 (conftest), but for the tests marked gpu: the exact
#: cases hold to 1e-10, which Jacobi, taken by ``auto`` on the GPU, does not reach (its Newton stops at tol;
#: measured 1e-9, 4e-6 for the finite differences, reactions of 1e-11 for separated bodies, whose contact forces
#: stay exactly zero); `test_the_gpu_equals_the_cpu` compares the two
pytestmark = pytest.mark.usefixtures("on_the_cpu")
CELLS = ("quad4", "tri3", "quad8", "tri6")
HYPOTHESES = ("plane_strain", "plane_stress", "axisymmetric")
E, NU, C = 1000.0, 0.3, 100.0


def plate(nx, ny, width, height, cell="quad4", origin=(0.0, 0.0)):
    """A rectangle of ``cell`` (quad4, tri3, or their quadratic quad8, tri6)."""
    mesh = rectangle(nx, ny, width, height, origin=origin,
                     cell_type="tri3" if cell in ("tri3", "tri6") else "quad4")
    return mesh.with_degree(2) if cell in ("quad8", "tri6") else mesh


def modulus(hypothesis, E=E, nu=NU):
    """The modulus of a uniaxial stress state: E / (1 - nu^2) in plane strain, E otherwise."""
    return E / (1.0 - nu ** 2) if hypothesis == "plane_strain" else E


def area(hypothesis, width):
    """The area of the contact face of a block of width ``width`` (thickness 1; a disc in axisymmetry)."""
    return np.pi * width ** 2 if hypothesis == "axisymmetric" else width


def setup_of(mesh, hypothesis):
    """The setup of ``mesh``: the material "polymer" (E, NU) and the elements "bodies" of every cell."""
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.elements("bodies", formulation=hypothesis)
    return setup


def on_the_ground(setup):
    """The rigid "floor": the line y = 0, the body above it."""
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))


# ----------------------------------------------------------------------------------------- the law
def test_the_law_takes_the_open_branch_at_zero_gap():
    """No sticking: at g = 0 the force and the tangent stiffness are zero (the open side); closed, the force
    is k <-g> and the stiffness k."""
    law = dj.elements.contact
    gap = jnp.array([0.0, -2.0, 3.0])
    k = jnp.array([5.0, 7.0, 11.0])
    np.testing.assert_array_equal(law.penetration(gap), [0.0, 2.0, 0.0])
    np.testing.assert_array_equal(jax.grad(law.energy)(gap, k), [0.0, -14.0, 0.0])
    np.testing.assert_array_equal(jnp.diag(jax.hessian(law.energy)(gap, k)), [0.0, 7.0, 0.0])
    assert float(law.energy(gap, k)) == 14.0
    assert float(law.penalty(100.0, 2e11, 0.5)) == 4e13


# ------------------------------------------------------------------------------- exact block cases
@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("hypothesis", HYPOTHESES)
def test_a_block_pressed_on_a_rigid_line_is_exact(cell, hypothesis):
    """A block on y = 0 pressed by u_y = -delta on its top, free to expand sideways (frictionless): uniform
    uniaxial stress p = delta / (1 / kappa + H / E'), penetration q = p / kappa, kappa = c E / h. The penalty
    forces of a uniform penetration are the consistent loads of a uniform pressure: every element
    represents it exactly, under every hypothesis. In plane, of thickness T: the stiffness of the cells and the
    weights of the pairs both carry it, so that p and q do not depend on it and the force is p W T. Pressures,
    gaps, reaction and contact forces to 1e-10."""
    W, H, nx, delta, T = 1.0, 2.0, 4, 1e-3, 0.25
    mesh = plate(nx, 6, W, H, cell)
    s = mesh.node_sets
    setup = setup_of(mesh, hypothesis)
    planar = hypothesis != "axisymmetric"
    if planar:
        setup.elements("bodies", formulation=hypothesis, thickness=T)      # declared again
    setup.displacement("symmetry", nodes="x0", x=0.0)
    setup.displacement("press", nodes="y1", y=-delta)
    on_the_ground(setup)
    setup.contact("touch", slave="y0", master="floor", penalty=C)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure, tol=1e-12)
    kappa = C * E / (W / nx)
    p = delta / (1.0 / kappa + H / modulus(hypothesis))
    P = p * area(hypothesis, W) * (T if planar else 1.0)
    state = result.contact
    np.testing.assert_array_equal(structure.contact_nodes, s["y0"])
    np.testing.assert_allclose(state.gap, -p / kappa, rtol=1e-10)
    weighted = np.asarray(state.force[structure.contact_nodes, 1]) > 0         # the axis corner of a line3 weighs 0
    np.testing.assert_allclose(np.asarray(state.pressure)[weighted], p, rtol=1e-10)
    np.testing.assert_allclose(-jnp.sum(result.reactions[s["y1"], 1]), P, rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(state.force[:, 1]), P, rtol=1e-10)
    np.testing.assert_allclose(state.energy, 0.5 * P * p / kappa, rtol=1e-9)
    assert int(result.iterations) <= 4


@pytest.mark.parametrize("hypothesis", ("plane_strain", "plane_stress"))
@pytest.mark.parametrize("cell", ("quad4", "tri6"))
def test_an_inclined_rigid_line_is_exact(cell, hypothesis):
    """The block and the line turned by 30 degrees; the exact field (uniaxial stress along the normal n,
    free expansion along the tangent t) imposed on the top face, both components: the solution is that field
    everywhere, the pressure p and the contact forces along n only (no friction)."""
    W, H, nx, p = 1.0, 2.0, 4, 3.0
    angle = np.pi / 6
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    local = plate(nx, 6, W, H, cell)
    mesh = Mesh(local.nodes[:, :2] @ rotation.T, local.cells, local.node_sets)
    t, n = rotation[:, 0], rotation[:, 1]
    kappa = C * E / (W / nx)
    eps_n = -p / modulus(hypothesis)
    eps_t = NU * (1.0 + NU) * p / E if hypothesis == "plane_strain" else NU * p / E
    xl = local.nodes[:, :2]
    exact = (eps_t * xl[:, :1]) * t + (-p / kappa + eps_n * xl[:, 1:]) * n
    setup = setup_of(mesh, hypothesis)
    setup.displacement("press", nodes="y1", x=exact[:, 0], y=exact[:, 1])     # a field: its entries on y1 count
    setup.rigid("floor", point=(0.0, 0.0), normal=n)
    setup.contact("touch", slave="y0", master="floor", penalty=C)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure, tol=1e-12)
    np.testing.assert_allclose(result.displacement, exact, rtol=0, atol=1e-10 * np.abs(exact).max())
    np.testing.assert_allclose(result.contact.pressure, p, rtol=1e-10)
    np.testing.assert_allclose(result.contact.gap, -p / kappa, rtol=1e-10)
    force = np.asarray(result.contact.force)
    np.testing.assert_allclose(force @ t, 0.0, atol=1e-12 * p * W)
    np.testing.assert_allclose((force @ n).sum(), p * W, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(result.reactions).sum(axis=0), -p * W * n, rtol=0, atol=1e-10 * p * W)


def two_blocks(cell, hypothesis, n_lower, n_upper, H1=1.0, H2=2.0, W=1.0, delta=1e-3):
    """A block of n_upper cells across (slave, on top) on a block of n_lower cells (master, below), sharing
    the line y = 0; the lower one held on its bottom ("base"), both on their axis or symmetry line x = 0, the upper
    one pressed by u_y = -delta on its top ("press", the value ``"press.y"``)."""
    mesh = stack(plate(n_lower, 3, W, H2, cell, origin=(0.0, -H2)), plate(n_upper, 5, W, H1, cell))
    setup = setup_of(mesh, hypothesis)
    setup.displacement("symmetry", nodes=["lower_x0", "upper_x0"], x=0.0)
    setup.displacement("base", nodes="lower_y0", y=0.0)
    setup.displacement("press", nodes="upper_y1", y=-delta)
    setup.contact("touch", slave="upper_y0", master="lower_y1", penalty=C)
    return mesh, setup.build()


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("hypothesis", ("plane_strain", "axisymmetric"))
def test_a_coincident_deformable_master_is_exact(cell, hypothesis):
    """Two blocks with coincident nodes on y = 0, the lower one (master) three times stiffer: uniform stress
    p = delta / (1 / kappa + H1 / E1' + H2 / E2'), with kappa = c E_master / h: pressures, gaps, the force
    through the contact and the reactions on both ends to 1e-10; the contact forces sum to zero."""
    W, H1, H2, nx, delta = 1.0, 1.0, 2.0, 4, 1e-3
    mesh, structure = two_blocks(cell, hypothesis, nx, nx)
    n_lower = sum(c.shape[0] for c in plate(nx, 3, W, H2, cell).cells.values())
    Es = jnp.where(jnp.arange(structure.n_cells) < n_lower, 3.0 * E, E)
    result = dj.analysis.static_analysis(structure, {"polymer.E": Es, "press.y": -delta}, tol=1e-12)
    kappa = C * 3.0 * E / (W / nx)
    p = delta / (1.0 / kappa + H1 / modulus(hypothesis) + H2 / modulus(hypothesis, 3.0 * E))
    P = p * area(hypothesis, W)
    state, s = result.contact, mesh.node_sets
    np.testing.assert_allclose(state.gap, -p / kappa, rtol=1e-10)
    weighted = np.asarray(state.force[structure.contact_nodes, 1]) > 0
    np.testing.assert_allclose(np.asarray(state.pressure)[weighted], p, rtol=1e-10)
    np.testing.assert_allclose(-jnp.sum(result.reactions[s["upper_y1"], 1]), P, rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(result.reactions[s["lower_y0"], 1]), P, rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(state.force[s["upper_y0"], 1]), P, rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(state.force, axis=0), 0.0, atol=1e-12 * P)


@pytest.mark.parametrize("cell, tolerance", [("quad4", 0.05), ("tri3", 0.05), ("quad8", 0.01), ("tri6", 0.01)])
@pytest.mark.parametrize("hypothesis", ("plane_strain", "axisymmetric"))
def test_a_non_coincident_deformable_master(cell, tolerance, hypothesis):
    """The slave finer than the master (7 cells across on 3): the force through the contact equals the
    reactions to round-off and sums to zero over both surfaces; the one-pass node-to-segment contact does not
    pass the patch test, so the pressure is uniform within a few percent only, and the total force within 1e-4
    of the coincident value. In axisymmetry the node on the axis, whose weight is small (zero for a line3),
    is left out: its pressure is off by 10 % (quad4) and more."""
    W, H1, H2, delta = 1.0, 1.0, 2.0, 1e-3
    mesh, structure = two_blocks(cell, hypothesis, 3, 7)
    result = dj.analysis.static_analysis(structure, {"press.y": -delta}, tol=1e-12)
    kappa = C * E / (W / 7)
    p = delta / (1.0 / kappa + (H1 + H2) / modulus(hypothesis))
    P = p * area(hypothesis, W)
    state, s = result.contact, mesh.node_sets
    top = -float(jnp.sum(result.reactions[s["upper_y1"], 1]))
    np.testing.assert_allclose(jnp.sum(result.reactions[s["lower_y0"], 1]), top, rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(state.force[s["upper_y0"], 1]), top, rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(state.force, axis=0), 0.0, atol=1e-12 * P)
    np.testing.assert_allclose(top, P, rtol=1e-4)
    off_axis = mesh.nodes[structure.contact_nodes, 0] > 0
    np.testing.assert_allclose(np.asarray(state.pressure)[off_axis], p, rtol=tolerance)


# ---------------------------------------------------------------------------------- a curved body
R_CAP, W_CAP, H_CAP = 1.0, 0.4, 0.6


def cap(nx=16, ny=8, cell="quad4"):
    """A block [0, W] x [0, H] whose bottom is bent to the circle of radius R tangent to y = 0 at the origin,
    its cells graded towards the origin: near its contact point, a cylinder (plane) or a sphere
    (axisymmetric, x the radius); x = 0 is its symmetry line or its axis."""
    flat = plate(nx, ny, W_CAP, H_CAP, cell)
    x, y = W_CAP * (flat.nodes[:, 0] / W_CAP) ** 1.5, H_CAP * (flat.nodes[:, 1] / H_CAP) ** 1.5
    nodes = np.c_[x, y + (1.0 - y / H_CAP) * (R_CAP - np.sqrt(R_CAP ** 2 - x ** 2))]
    return Mesh(nodes, flat.cells, flat.node_sets)


@pytest.fixture(scope="module", params=("plane_strain", "axisymmetric"))
def curved(request):
    """The cap on the rigid line y = 0, pressed by delta on its top: (mesh, structure, P, exponent), with P
    the force on the line as a function of (E, nu, s, delta), s the scale of a homothety about the contact
    point (R s, W s, H s), and the exponent of the size in P (1 in plane, 2 in axisymmetry)."""
    hypothesis = request.param
    mesh = cap()
    s = mesh.node_sets
    setup = setup_of(mesh, hypothesis)
    setup.displacement("symmetry", nodes="x0", x=0.0)
    setup.displacement("press", nodes="y1", y=-DELTA)
    on_the_ground(setup)
    setup.contact("touch", slave="y0", master="floor", penalty=C)
    structure = setup.build()

    def solve(E, nu, scale, delta, **settings):
        model = structure.with_nodes(scale * jnp.asarray(mesh.nodes))
        return dj.analysis.static_analysis(model, {"polymer.E": E, "polymer.nu": nu, "press.y": -delta}, **settings)

    def force(E, nu, scale, delta):
        return -jnp.sum(solve(E, nu, scale, delta).reactions[s["y1"], 1])

    def width(E, nu, scale, delta):
        """b from the moments of the contact forces: b^2 = 4 sum F x^2 / sum F (a^2 = 5/2 ... in axisymmetry)."""
        F = solve(E, nu, scale, delta).contact.force[structure.contact_nodes, 1]
        x = scale * mesh.nodes[structure.contact_nodes, 0]
        factor = 2.5 if hypothesis == "axisymmetric" else 4.0
        return jnp.sqrt(factor * jnp.sum(F * x ** 2) / jnp.sum(F))

    return mesh, structure, solve, force, width, (2 if hypothesis == "axisymmetric" else 1)


DELTA = 4e-3


def test_the_contact_forces_balance_the_reactions(curved):
    """The equilibrium of the cap: the contact forces on the line equal the reaction on the top to 1e-8, in
    force (along y; zero along x but for the symmetry line) and in moment."""
    mesh, structure, solve, *_ = curved
    result = solve(E, NU, 1.0, DELTA)
    state = result.contact
    closed = np.asarray(state.gap) < 0
    assert 3 <= closed.sum() < closed.size - 3
    total = jnp.sum(result.reactions + state.force, axis=0)
    P = float(jnp.sum(state.force[:, 1]))
    np.testing.assert_allclose(total[1], 0.0, atol=1e-8 * P)
    values = structure.values                                               # E and NU declared
    np.testing.assert_allclose(state.force, -jax.grad(dj.model.contact._energy, argnums=2)(structure, values,
                                                                                          result.displacement))
    np.testing.assert_allclose(state.energy, dj.model.contact._energy(structure, values, result.displacement))
    np.testing.assert_array_equal(np.asarray(state.pressure)[~closed], 0.0)
    assert int(result.iterations) <= 8


def test_exact_identities(curved):
    """The penalty problem is homogeneous: kappa = c E / h makes P linear in E (displacements driven), so
    E dP/dE = P, d2P/dE2 = 0, and the contact width (moments of the forces) does not depend on E; scaling
    the model by s about its contact point and delta with it scales P by s (plane, per unit thickness) or
    s^2 (axisymmetric): s dP/ds + delta dP/ddelta = P or 2 P. All to 1e-8."""
    mesh, structure, solve, force, width, exponent = curved
    P, (dE, ds, dd) = jax.value_and_grad(force, argnums=(0, 2, 3))(E, NU, 1.0, DELTA)
    np.testing.assert_allclose(E * dE / P, 1.0, rtol=0, atol=1e-8)
    np.testing.assert_allclose((ds + DELTA * dd) / P, exponent, rtol=0, atol=1e-8)
    d2E = jax.grad(jax.grad(force))(E, NU, 1.0, DELTA)
    np.testing.assert_allclose(E ** 2 * d2E / P, 0.0, atol=1e-8)
    b, db = jax.value_and_grad(width)(E, NU, 1.0, DELTA)
    np.testing.assert_allclose(E * db / b, 0.0, atol=1e-8)
    assert 0.0 < float(b) < W_CAP / 2


@pytest.mark.slow
def test_derivatives_match_finite_differences_within_one_active_set(curved):
    """grad of P in (nu, s, delta) and its jvp, against central differences whose two ends keep the same
    closed pairs as the point (the solution is smooth there); jacfwd = jacrev; d2P/dnu2 against the
    differences of the gradient."""
    mesh, structure, solve, force, width, _ = curved
    args = jnp.array([NU, 1.0, DELTA])
    fun = lambda a: force(E, a[0], a[1], a[2])
    closed = lambda a: np.asarray(solve(E, a[0], a[1], a[2]).contact.gap) < 0
    gradient = jax.grad(fun)(args)
    for k, step in enumerate((1e-5, 1e-6, 1e-6 * DELTA)):
        e = jnp.zeros(3).at[k].set(step)
        np.testing.assert_array_equal(closed(args + e), closed(args - e))
        fd = (fun(args + e) - fun(args - e)) / (2 * step)
        np.testing.assert_allclose(gradient[k], fd, rtol=1e-6)
    np.testing.assert_allclose(jax.jacfwd(fun)(args), jax.jacrev(fun)(args), rtol=1e-10)
    tangent = jnp.array([1.0, -2.0, 3.0 * DELTA])
    np.testing.assert_allclose(jax.jvp(fun, (args,), (tangent,))[1], gradient @ tangent, rtol=1e-10)
    dnu = lambda nu: jax.grad(force, argnums=1)(E, nu, 1.0, DELTA)
    second = jax.grad(dnu)(NU)
    np.testing.assert_allclose(second, (dnu(NU + 1e-5) - dnu(NU - 1e-5)) / 2e-5, rtol=1e-5)


def test_a_force_displacement_curve_by_vmap_and_no_recompilation(curved):
    """The P-delta curve in one call (vmap over the imposed displacement "press.y") equals the loop to 1e-12; new
    values of E, nu or delta reuse the compiled program."""
    mesh, structure, solve, force, *_ = curved
    deltas = jnp.array([0.5, 1.0, 2.0, 4.0]) * DELTA
    curve = jax.vmap(lambda d: force(E, NU, 1.0, d))(deltas)
    loop = jnp.array([force(E, NU, 1.0, d) for d in deltas])
    np.testing.assert_allclose(curve, loop, rtol=1e-12)
    assert np.all(np.diff(np.asarray(curve)) > 0)
    size = static._equilibrium._cache_size()
    solve(2.0 * E, 0.25, 1.0, 3 * DELTA)
    assert static._equilibrium._cache_size() == size


def test_jacobi_equals_the_factorization_with_contact(curved):
    """The pure-JAX path gives the same contact solution and gradient, to 1e-8."""
    mesh, structure, solve, *_ = curved
    pairs = structure.contact_nodes
    fun = lambda E, kind: solve(E, NU, 1.0, DELTA, preconditioner=kind).contact.force[pairs, 1]
    a, b = fun(E, "factorization"), fun(E, "jacobi")
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-8 * float(jnp.max(a)))
    ga = jax.grad(lambda E: jnp.sum(fun(E, "factorization")))(E)
    gb = jax.grad(lambda E: jnp.sum(fun(E, "jacobi")))(E)
    np.testing.assert_allclose(gb, ga, rtol=1e-8)


@pytest.mark.gpu
def test_the_gpu_equals_the_cpu(curved):
    """On the GPU (``jax.default_device``; ``auto`` takes Jacobi) the cap's contact forces and reactions, the
    gradient of P in (E, nu, s, delta) and, on a coincident deformable master, the contact forces equal those
    of the factorization on the CPU to 1e-8; each result lies on the device asked for."""
    mesh, structure, solve, force, *_ = curved
    master, two = two_blocks("quad8", "plane_strain", 4, 4)
    args = (E, NU, 1.0, DELTA)

    def run():
        result = solve(*args)
        gradient = jnp.stack(jax.grad(force, argnums=(0, 1, 2, 3))(*args))
        blocks = dj.analysis.static_analysis(two, {"press.y": -1e-3})
        return result.contact.force, result.reactions, gradient, blocks.contact.force

    devices = {platform: jax.devices(platform)[0] for platform in ("cpu", "gpu")}
    results = {}
    for platform, device in devices.items():
        with jax.default_device(device):
            results[platform] = run()
        assert all(next(iter(r.devices())).platform == platform for r in results[platform])
    for k, (cpu, gpu) in enumerate(zip(results["cpu"], results["gpu"])):
        if k == 2:                                                   # the gradient, component by component
            np.testing.assert_allclose(gpu, cpu, rtol=1e-8)
        else:                                                        # nodal fields, relative to their largest
            np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-8 * float(jnp.max(jnp.abs(cpu))))


def test_the_conjugate_gradient_takes_the_closed_pairs_plus_one_iterations(curved):
    """With K factorized as preconditioner, the Jacobian K + H_c (H_c of rank the number of closed pairs on a
    rigid line, never assembled) takes at most that number + 1 iterations of CG (+ 2 for round-off)."""
    mesh, structure, solve, *_ = curved
    result = solve(E, NU, 1.0, DELTA)
    closed = int(np.sum(np.asarray(result.contact.gap) < 0))
    dofmap, n = structure.dofmap, structure.dofmap.n_free
    _, hessian = jax.linearize(lambda u: jax.grad(dj.model.contact._energy, argnums=2)(structure, structure.values,
                                                                                         u), result.displacement)
    K = structure.stiffness()
    unknowns = jax.ShapeDtypeStruct((n,), jnp.float64)
    J = lx.FunctionLinearOperator(lambda z: K @ z + dofmap.restrict(hessian(dofmap.expand(z))), unknowns,
                                  tags=static._SPD)
    P = lx.FunctionLinearOperator(dj.linalg.factorize(K).solve, unknowns, tags=static._SPD)
    absolute = K.with_values(jnp.abs(K.values))
    magnitude = lx.FunctionLinearOperator(lambda z: absolute @ z, unknowns)
    b = jax.random.normal(jax.random.PRNGKey(0), (n,))
    solution = lx.linear_solve(J, b, static._PreconditionedCG(1e-12, 0.0, 10 * n, P, magnitude))
    np.testing.assert_allclose(J.mv(solution.value), b, rtol=0, atol=1e-10 * float(jnp.max(jnp.abs(b))))
    assert int(solution.stats["num_steps"]) <= closed + 3


def test_static_analysis_writes_the_contact_pairs(caplog, curved):
    """The settings of the analysis in full, its free dofs and its pairs: the DEBUG record after its INFO line (task
    MD7; texts)."""
    mesh, structure, solve, *_ = curved
    with caplog.at_level(logging.DEBUG, logger="dyna_jax"):
        solve(E, NU, 1.0, DELTA, preconditioner="factorization")
    short, message = [(r.levelno, r.getMessage()) for r in caplog.records if r.name == "dyna_jax.analysis.static"
                      and r.getMessage().startswith("static analysis: ")][:2]
    assert short[0] == logging.INFO and message[0] == logging.DEBUG
    assert f"{structure.dofmap.n_free} free dofs, {mesh.node_sets['y0'].size} contact pairs" in message[1]


# ------------------------------------------------------------------------------ no sticking, pairs
def test_bodies_pulled_apart_separate_freely():
    """Coincident blocks (gap 0 at the start) pulled apart: every pair opens by delta, no contact force, the
    lower block is not loaded; at zero displacement nothing is closed either (open branch at g = 0)."""
    delta = 1e-3
    mesh, structure = two_blocks("quad8", "plane_strain", 4, 4)
    s = mesh.node_sets
    rest = structure.contact_state(jnp.zeros((mesh.n_nodes, 2)))
    np.testing.assert_array_equal(rest.gap, 0.0)
    np.testing.assert_array_equal(rest.force, 0.0)
    assert float(rest.energy) == 0.0
    result = dj.analysis.static_analysis(structure, {"press.y": delta})
    np.testing.assert_allclose(result.contact.gap, delta, rtol=1e-10)
    np.testing.assert_array_equal(result.contact.force, 0.0)
    np.testing.assert_allclose(result.reactions, 0.0, atol=1e-12 * E * delta)
    np.testing.assert_allclose(result.displacement[s["upper_y0"], 1], delta, rtol=1e-10)


def test_a_body_held_by_the_contact_alone_is_refused():
    """K must be invertible: a body whose displacements leave a rigid-body mode free is refused by the static
    analysis, with what to do (the build keeps the message: a transient analysis takes a free body)."""
    lower, upper = plate(3, 3, 1.0, 1.0, origin=(0.0, -1.0)), plate(3, 3, 1.0, 1.0)
    mesh = stack(lower, upper)
    s = mesh.node_sets

    def held(hypothesis, displacements):
        """The setup of the two blocks in contact, with a displacement 0 per (nodes, components)."""
        setup = setup_of(mesh, hypothesis)
        for k, (nodes, components) in enumerate(displacements):
            setup.displacement(f"held_{k}", nodes=nodes, **dict.fromkeys(components, 0.0))
        setup.contact("touch", slave="upper_y0", master="lower_y1")
        return setup

    for hypothesis, displacements, free in [("plane_strain", [("lower_y0", "xy"), ("upper_x0", "x")], 1),
                                            ("plane_stress", [("lower_y0", "xy"), (s["upper_y1"][:1], "xy")], 1),
                                            ("axisymmetric", [("lower_y0", "xy"), ("upper_x0", "x")], 1),
                                            ("plane_strain", [("lower_y0", "xy")], 3)]:
        structure = held(hypothesis, displacements).build()
        assert f"{free} of its rigid-body modes" in structure.topology.unheld
        with pytest.raises(ValueError, match=f"static_analysis: a body of .* is not held by its displacements: "
                                             f"{free} of its rigid-body modes"):
            dj.analysis.static_analysis(structure)
    assert held("plane_strain", [("lower_y0", "xy"), (s["upper_y1"][:2], "xy")]).build().topology.unheld is None


def blocks(mesh):
    """The setup of two blocks of `stack`, the lower one held on its bottom ("base"), the upper one on its top
    ("press"), without contact."""
    setup = setup_of(mesh, "plane_strain")
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=0.0)
    return setup


def test_pairs_outside_the_master_and_at_a_convex_corner(caplog):
    """A slave wider than its master: the nodes beyond the master's end get no pair (and the build says how
    many). A slave beyond a convex corner of the master (top and right side of a block) is paired with the
    corner, along the normal of the facet it faces most."""
    mesh = stack(plate(4, 2, 1.0, 1.0, origin=(0.0, -1.0)), plate(6, 2, 1.5, 1.0))
    s = mesh.node_sets
    setup = blocks(mesh)
    setup.contact("touch", slave="upper_y0", master="lower_y1")
    with caplog.at_level(logging.INFO, logger="dyna_jax"):
        structure = setup.build()
    beyond = mesh.nodes[s["upper_y0"], 0] > 1.0 + 1e-12
    np.testing.assert_array_equal(np.sort(structure.contact_nodes), s["upper_y0"][~beyond])
    assert f"({beyond.sum()} slave nodes outside their master, without pair)" in caplog.text

    corner = stack(plate(4, 2, 1.0, 1.0, origin=(0.0, -1.0)), plate(2, 2, 0.2, 0.2, origin=(1.05, 0.05)))
    s = corner.node_sets
    setup = blocks(corner)
    setup.contact("touch", slave="upper_y0", master=["lower_y1", "lower_x1"])     # the union: top and right side
    structure = setup.build()
    np.testing.assert_array_equal(structure.contact_nodes, s["upper_y0"])
    x = corner.nodes[s["upper_y0"]]
    gap = structure.contact_state(jnp.zeros((corner.n_nodes, 2))).gap
    np.testing.assert_allclose(gap, np.maximum(x[:, 0] - 1.0, x[:, 1]), rtol=1e-12)


def test_declarations_refused():
    """The checks of a contact and of a rigid: at the declaration (the regions of the slave and the master, the
    penalty, a master that is no rigid nor region; the point and the normal of a rigid), and at the
    build (a slave entered in its master at the start, no slave node on the master)."""
    mesh = stack(plate(2, 2, 1.0, 1.0, origin=(0.0, -1.0)), plate(2, 2, 1.0, 1.0))
    s = mesh.node_sets
    setup = blocks(mesh)
    setup.contact("touch", slave="upper_y0", master="floor")
    setup.rigid("floor", point=(0.0, 0.1), normal=(0.0, 1.0))
    with pytest.raises(ValueError, match="entered the master initially"):
        setup.build()
    setup.rigid("floor", point=(0.0, -0.5), normal=(0.0, -1.0))                   # a normal pointing away
    with pytest.raises(ValueError, match="entered the master initially"):
        setup.build()
    # a node of the set on no facet of the skin (the centre of the upper block) is no slave node: the slave is
    # the facets of the skin whose nodes all belong to the set
    inner = blocks(mesh.with_sets(node_sets={"slave": np.r_[s["upper_y0"], 4 + mesh.n_nodes // 2]}))
    on_the_ground(inner)
    inner.contact("touch", slave="slave", master="floor")
    np.testing.assert_array_equal(inner.build().contact_nodes, s["upper_y0"])
    with pytest.raises(ValueError, match="slave='one' gives no facet"):
        blocks(mesh.with_sets(node_sets={"one": s["upper_y0"][:1]})).contact("touch", slave="one", master="floor")
    with pytest.raises(ValueError, match="share 3 nodes"):
        setup.contact("touch", slave="upper_y0", master="upper_y0")
    with pytest.raises(ValueError, match="a boolean mask was given"):
        setup.contact("touch", slave=np.zeros(4, dtype=bool), master="floor")
    with pytest.raises(ValueError, match=r"rows \(cell, side\) of shape \[n, 2\] expected"):     # numbers: facets
        setup.contact("touch", slave=np.array([-1, 3, 4]), master="floor")
    for rows in ([[-1, 0]], [[10 ** 6, 0]]):
        with pytest.raises(ValueError, match="cell indices outside"):
            setup.contact("touch", slave=np.array(rows), master="floor")
    with pytest.raises(ValueError, match="penalty= is positive"):
        setup.contact("touch", slave="upper_y0", master="floor", penalty=0.0)
    with pytest.raises(ValueError, match="normal is a nonzero vector"):
        setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 0.0))
    with pytest.raises(ValueError, match=r"point= is a vector \[2\]"):
        setup.rigid("floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="master 'polymer' is the material 'polymer'"):
        setup.contact("touch", slave="upper_y0", master="polymer")
    apart = blocks(stack(plate(2, 2, 1.0, 1.0, origin=(0.0, -1.0)), plate(2, 2, 1.0, 1.0, origin=(2.0, 0.0))))
    apart.contact("touch", slave="upper_y0", master="lower_y1")
    with pytest.raises(ValueError, match="no slave node projects on the master"):
        apart.build()
    plain = blocks(mesh).build()
    with pytest.raises(ValueError, match="no contact"):
        plain.contact_state(jnp.zeros((mesh.n_nodes, 2)))
    assert plain.contact_nodes.shape == (0,)
    setup = blocks(mesh)
    setup.contact("touch", slave="upper_y0", master="lower_y1")
    with pytest.raises(ValueError, match="nodal displacements"):
        setup.build().contact_state(jnp.zeros((mesh.n_nodes, 3)))
