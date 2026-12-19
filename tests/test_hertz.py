"""Hertz contact: the penalty contact (`model.Setup.contact`) solved by `analysis.static_analysis` on the quarter
disc of `meshes/disc.py`, against the closed forms of Hertz (Johnson, *Contact Mechanics*, 1985, chapter 4),
and the identities that hold exactly whatever the mesh.

The four cases, all driven by an imposed displacement u_y = -delta on the flat cut of the disc (``TOP``, the
displacement "press", its value ``"press.y"``; u_x = 0 on the axis), the load P being the reaction:

* ``cylinder``: a cylinder on a rigid plane, plane strain, E* = E / (1 - nu^2);
* ``stress``: a disc on a rigid plane, plane stress, E* = E;
* ``block``: a cylinder on an elastic block of the same material, non-coincident meshes (the block 1.4 times
  coarser: the slave is the finer surface), E* = E / (2 (1 - nu^2)): the deformable master and the
  combination of the moduli;
* ``sphere``: a sphere on a rigid plane, axisymmetric (the quarter disc turned about its axis).

Hertz: in plane (P per unit length) b = sqrt(4 P R / (pi E*)), p0 = 2 P / (pi b), p(x) = p0 sqrt(1 - x^2/b^2);
for the sphere a = (3 P R / (4 E*))^(1/3), p0 = 3 P / (2 pi a^2). The measured b and a come from the moments
of the contact forces F, so that they stay differentiable: b^2 = 4 sum F x^2 / sum F, a^2 = 5/2 sum F r^2 /
sum F; p0 = 2 P / (pi b) or 3 P / (2 pi a^2) with them; the quarter disc carries half of the cylinder's P.
They are compared with Hertz at the measured P. Settings of the plan (§8): c = 100, b / R ~ 0.05, the
contact zone meshed with h ~ b / 10 (default) or b / 20 (``slow``), each with its tolerances (`TOLERANCES`).
Hertz is asymptotic (b << R): these are engineering tolerances on the physics. The code is checked exactly
by the balance of forces and by the identities of the penalty problem, homogeneous in E and in the size
(1e-8, at both resolutions), and in `test_contact.py` by the block pressed on a rigid line (4 elements x 3
hypotheses, exact to 1e-10). Not tested: the delta-P relation in plane (logarithms, the cut matters); the
approach of the sphere against a^2 / R (true to O(a / R) only).

The tests marked ``gpu`` compare the GPU (``preconditioner="auto"`` takes Jacobi there) with the CPU; the others
run on the CPU, also with ``DYNA_JAX_GPU=1`` (conftest's `on_the_cpu`).
"""
import functools
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from disc import block, combine, disc

#: on the CPU (the factorization) also with DYNA_JAX_GPU=1, but for the tests marked gpu (conftest): there
#: ``auto`` would take Jacobi, whose Newton stops at tol (measured: the balance of the sphere at 3e-8, the
#: homothety identity at 1e-7, not 1e-8), with XLA's deterministic scatter-adds (13.5 min instead of 2)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
CELLS = ("quad4", "tri3", "quad8", "tri6")
E, NU, R, C = 1000.0, 0.3, 1.0, 100.0
B = 0.05 * R                     # the contact half-width (or radius) sought, b / R = 0.05
FINE = 1.5 * B                   # the cells keep the size h over this length from the contact point
MASTER = 1.4                     # cells of the elastic block, relative to those of the disc (the slave)
RESOLUTIONS = {"default": 10, "slow": 20}                       # h = b / 10 or b / 20
#: the cells of each case at h = b / 10 (a model compiles and solves in 5 to 15 s); all four at b / 20
DEFAULT_CELLS = {"cylinder": CELLS, "stress": ("quad4", "quad8"), "block": ("quad4", "quad8"),
                 "sphere": ("quad4", "quad8")}
#: delta for b ~ B (approach of the cut); in plane b depends on delta only, whatever E*
DELTA = {"cylinder": 5e-3, "stress": 5e-3, "block": 5e-3, "sphere": 2.5e-3}
#: the P-delta curve (vmap): delta times these factors, the second one the point compared with Hertz
FACTORS = {"cylinder": (0.7, 1.0, 1.4, 2.0), "sphere": (0.7, 1.0, 1.4, 2.0), "stress": (1.0,), "block": (1.0,)}
#: The ``tol`` of the analyses of `test_exact_identities_on_the_hertz_meshes`: the identities hold exactly, but at the
#: default 1e-10 their error is where Newton and its conjugate gradients stop, which the round-off of the factorization
#: that preconditions them moves. Measured, the homothety at the default tol on the four cases of the test at delta
#: times 1, 1.003 and 0.997: up to 2.6e-7 with SuperLU's partial pivoting (1.05e-9 at the delta of the test), up to
#: 5.1e-8 in its symmetric mode (task P2; 2.1e-8 at the delta of the test, the sphere in quad8, b / 20), the factors at
#: backward errors 8.6e-18 and 1.3e-17; at 1e-12, 9.1e-10 and 1.9e-9 there (the round-off floor of the near
#: cancellation, 1e-9).
IDENTITY_TOL = 1e-12
#: relative tolerances (default, slow) of the plan, §8
TOLERANCES = {
    "b": {"linear": (0.04, 0.025), "quadratic": (0.03, 0.015)},
    "p0": {"linear": (0.06, 0.04), "quadratic": (0.04, 0.025)},
    "profile": (0.04, 0.02),     # root mean square on |x| < 0.8 b, over p0
    "exponent": (0.03, 0.015),   # absolute, on 1/2 (plane) and 1/3 (sphere)
    "block": {"b": (0.05, 0.03), "p0": (0.08, 0.05)},
    "sphere": {"b": (0.04, 0.025), "p0": (0.06, 0.04)},
}


def modulus(case):
    """E* of the case."""
    return {"cylinder": E / (1 - NU ** 2), "stress": E, "block": E / (2 * (1 - NU ** 2)),
            "sphere": E / (1 - NU ** 2)}[case]


def hertz(P, case):
    """b (a for the sphere) and p0 of Hertz at the load P."""
    if case == "sphere":
        a = (3 * P * R / (4 * modulus(case))) ** (1 / 3)
        return a, 3 * P / (2 * np.pi * a ** 2)
    b = np.sqrt(4 * P * R / (np.pi * modulus(case)))
    return b, 2 * P / (np.pi * b)


def tolerance(case, quantity, cell, resolution):
    k = list(RESOLUTIONS).index(resolution)
    if case in ("block", "sphere"):
        return TOLERANCES[case][quantity][k]
    return TOLERANCES[quantity]["quadratic" if cell in ("quad8", "tri6") else "linear"][k]


@functools.lru_cache(maxsize=None)
def model(case, cell, resolution):
    """(mesh, structure, the nodes where u_y = -delta) of the case, its contact zone meshed with h = b / n: the
    material "polymer", u_y = -delta by the displacement "press" (its value ``"press.y"``, -DELTA declared)."""
    h = B / RESOLUTIONS[resolution]
    hypothesis = {"stress": "plane_stress", "sphere": "axisymmetric"}.get(case, "plane_strain")
    if case == "block":
        mesh = combine({"DISC": disc(R, h, fine=FINE, cell_type=cell),
                        "BLOCK": block(R, R, MASTER * h, fine=FINE, top=-R, cell_type=cell)})
        top = "DISC.TOP"
    else:
        mesh = disc(R, h, fine=FINE, cell_type=cell)
        top = "TOP"
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU)
    setup.elements("bodies", formulation=hypothesis)
    if case == "block":
        setup.displacement("symmetry", nodes=["DISC.AXIS", "BLOCK.AXIS"], x=0.0)
        setup.displacement("press", nodes=top, y=-DELTA[case])
        setup.displacement("base", nodes="BLOCK.BOTTOM", y=0.0)
        setup.contact("touch", slave="DISC.ARC", master="BLOCK.TOP", penalty=C)
    else:
        setup.displacement("symmetry", nodes="AXIS", x=0.0)
        setup.displacement("press", nodes=top, y=-DELTA[case])
        setup.rigid("floor", point=(0.0, -R), normal=(0.0, 1.0))
        setup.contact("touch", slave="ARC", master="floor", penalty=C)
    return mesh, setup.build(), mesh.node_sets[top]


def measured(case, force, x):
    """P, b (a) and p0 from the vertical contact forces ``force`` on the slave nodes at abscissas ``x``."""
    total = jnp.sum(force, axis=-1)
    if case == "sphere":
        a = jnp.sqrt(2.5 * jnp.sum(force * x ** 2, axis=-1) / total)
        return total, a, 3 * total / (2 * jnp.pi * a ** 2)
    b = jnp.sqrt(4 * jnp.sum(force * x ** 2, axis=-1) / total)
    return 2 * total, b, 4 * total / (jnp.pi * b)       # P = twice the force on the half model


@functools.lru_cache(maxsize=None)
def solved(case, cell, resolution):
    """The case solved for every delta of its curve in one call (``jax.vmap``): P, b, p0 [n_delta], the
    pressure [n_pairs] and the slave forces at the reference delta, the residual balance of the forces."""
    mesh, structure, top = model(case, cell, resolution)
    nodes = structure.contact_nodes
    x = jnp.asarray(mesh.nodes[nodes, 0])

    def one(delta):
        result = dj.analysis.static_analysis(structure, {"press.y": -delta})
        F = result.contact.force[nodes, 1]
        # every external force along y (the rigid plane takes -sum F), and the disc alone: its cut against
        # the contact forces on it (the same sum on a rigid plane)
        balance = jnp.stack([jnp.sum(result.reactions[:, 1] + result.contact.force[:, 1]),
                             jnp.sum(result.reactions[top, 1]) + jnp.sum(F)])
        return measured(case, F, x), result.contact.pressure, F, balance, result.iterations

    deltas = DELTA[case] * jnp.asarray(FACTORS[case])
    (P, b, p0), pressure, F, balance, iterations = jax.vmap(one)(deltas)
    k = FACTORS[case].index(1.0)
    out = dict(P=np.asarray(P), b=np.asarray(b), p0=np.asarray(p0), pressure=np.asarray(pressure[k]),
               force=np.asarray(F[k]), x=np.asarray(x), balance=np.asarray(balance),
               iterations=np.asarray(iterations), k=k)
    jax.clear_caches()        # one compiled program per mesh: release it (vm.max_map_count, see conftest)
    return out


def carrying(force):
    """The pairs that carry a force: the corner on the axis of an axisymmetric line3, whose consistent weight
    (the integral of N_0 2 pi r) vanishes, carries one of round-off (1e-8 of the largest) and is left out."""
    return force > 1e-6 * np.max(force)


def cases(names, cells=None):
    """The parameters (case, cell, resolution): at h = b / 10 the cells of `DEFAULT_CELLS`, at b / 20
    (``slow``) the four; or those of ``cells`` = {resolution: cells}."""
    cells = cells or {}
    return [pytest.param(name, cell, resolution, id=f"{name}-{cell}-b/{n}",
                         marks=(pytest.mark.slow,) if resolution == "slow" else ())
            for resolution, n in RESOLUTIONS.items() for name in names
            for cell in cells.get(resolution, DEFAULT_CELLS[name] if resolution == "default" else CELLS)]


@pytest.mark.parametrize("case, cell, resolution", cases(("cylinder", "stress", "block", "sphere")))
def test_half_width_and_peak_pressure_against_hertz(case, cell, resolution):
    """b (a) and p0 within the tolerances of the plan at the measured P, b / R about 0.05, and the balance
    of the contact forces and the reactions to 1e-8 for every delta of the curve."""
    out = solved(case, cell, resolution)
    k = out["k"]
    b_hertz, p0_hertz = hertz(out["P"][k], case)
    assert 0.045 < b_hertz / R < 0.056
    assert abs(out["b"][k] / b_hertz - 1) < tolerance(case, "b", cell, resolution)
    assert abs(out["p0"][k] / p0_hertz - 1) < tolerance(case, "p0", cell, resolution)
    np.testing.assert_allclose(out["balance"] / out["P"][:, None], 0.0, atol=1e-8)
    assert np.all(out["iterations"] <= 12)
    loaded = np.count_nonzero(carrying(out["force"]))
    assert loaded >= 0.8 * RESOLUTIONS[resolution]   # the contact zone spans about b / h cells


@pytest.mark.parametrize("case, cell, resolution", cases(("cylinder", "stress", "sphere")))
def test_pressure_profile_against_the_ellipse(case, cell, resolution):
    """The nodal pressure kappa <-g> against p0 sqrt(1 - x^2 / b^2) of Hertz at the measured P: root mean
    square over the nodes with |x| < 0.8 b, relative to p0. In axisymmetry the corner on the axis of a line3
    has a zero weight (a force of round-off: its pressure, 10 % above p0, means nothing) and is left out."""
    out = solved(case, cell, resolution)
    b_hertz, p0_hertz = hertz(out["P"][out["k"]], case)
    x, p = out["x"], out["pressure"]
    inside = (x < 0.8 * b_hertz) & carrying(out["force"])
    assert inside.sum() >= 0.7 * RESOLUTIONS[resolution]
    exact = p0_hertz * np.sqrt(1 - x[inside] ** 2 / b_hertz ** 2)
    assert np.sqrt(np.mean((p[inside] - exact) ** 2)) / p0_hertz < TOLERANCES["profile"][
        list(RESOLUTIONS).index(resolution)]
    np.testing.assert_array_equal(p[x > 1.5 * b_hertz], 0.0)


@pytest.mark.parametrize("case, cell, resolution", cases(("cylinder", "sphere")))
def test_exponent_of_the_load_curve(case, cell, resolution):
    """b grows as P^(1/2) in plane and a as P^(1/3) for the sphere: the secants of log b against log P on
    the curve computed in one ``vmap`` over delta (0.7 to 2 times the reference), within the tolerance."""
    out = solved(case, cell, resolution)
    assert np.all(np.diff(out["P"]) > 0)
    secants = np.diff(np.log(out["b"])) / np.diff(np.log(out["P"]))
    expected = 1 / 3 if case == "sphere" else 1 / 2
    np.testing.assert_allclose(secants, expected, rtol=0,
                               atol=TOLERANCES["exponent"][list(RESOLUTIONS).index(resolution)])


@pytest.mark.parametrize("case, cell, resolution",
                         cases(("cylinder", "sphere"), {"default": ("quad4",), "slow": ("quad8",)}))
def test_exact_identities_on_the_hertz_meshes(case, cell, resolution):
    """The penalty problem is homogeneous: kappa = c E / h makes P linear in E, so E dP/dE = P, d2P/dE2 = 0
    and db/dE = 0; a homothety of ratio s about the contact point (R s) with delta s scales P by s in plane
    and s^2 in axisymmetry: R dP/dR + delta dP/ddelta = P or 2 P. All to 1e-8, at both resolutions, the analyses
    at ``tol`` = `IDENTITY_TOL`."""
    mesh, structure, top = model(case, cell, resolution)
    nodes = structure.contact_nodes
    centre = jnp.array([0.0, -R, 0.0])
    X = jnp.asarray(mesh.nodes)

    def load_and_width(p):
        """[P, b] at p = (E, s, delta)."""
        E, scale, delta = p
        model_s = structure.with_nodes(centre + scale * (X - centre))
        result = dj.analysis.static_analysis(model_s, {"polymer.E": E, "press.y": -delta}, tol=IDENTITY_TOL)
        P, b, _ = measured(case, result.contact.force[nodes, 1], scale * X[nodes, 0])
        return jnp.stack([P, b])

    delta = DELTA[case]
    # forward over forward in E: [P, b], their first and second derivatives, in one program
    in_E = lambda E: load_and_width(jnp.stack([E, 1.0, delta]))
    ((P, b), (dP, db)), (_, (d2P, _)) = jax.jvp(lambda E: jax.jvp(in_E, (E,), (1.0,)), (E,), (1.0,))
    np.testing.assert_allclose(E * dP / P, 1.0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(E ** 2 * d2P / P, 0.0, atol=1e-8)
    np.testing.assert_allclose(E * db / b, 0.0, atol=1e-8)
    # the homothety, in reverse mode: R dP/dR + delta dP/ddelta. (A jvp along the direction (s, delta) =
    # (1, delta) itself is exact to 1e-8 only: the solution scales with it, and the right-hand side of its
    # tangent solve, -dR/ds - delta dR/ddelta, nearly cancels: its round-off floor is that of the terms.)
    dR, dd = jax.grad(lambda s, d: load_and_width(jnp.stack([E, s, d]))[0], argnums=(0, 1))(1.0, delta)
    np.testing.assert_allclose((dR + delta * dd) / P, 2.0 if case == "sphere" else 1.0, rtol=0, atol=1e-8)


@pytest.mark.gpu
@pytest.mark.parametrize("case", ("cylinder", "sphere"))
def test_on_the_gpu_the_hertz_curve_equals_the_cpu(caplog, case):
    """On the GPU (``jax.default_device``), ``auto`` takes Jacobi; the P-delta curve by vmap, b and dP/dE
    equal those of the factorization on the CPU to 1e-8 (quad4, h = b / 10)."""
    mesh, structure, top = model(case, "quad4", "default")
    nodes = structure.contact_nodes
    x = jnp.asarray(mesh.nodes[nodes, 0])

    def load_and_width(E, delta):
        result = dj.analysis.static_analysis(structure, {"polymer.E": E, "press.y": -delta})
        return measured(case, result.contact.force[nodes, 1], x)[:2]

    deltas = DELTA[case] * jnp.asarray(FACTORS[case])
    run = lambda: (jax.vmap(lambda d: load_and_width(E, d))(deltas),
                   jax.grad(lambda E: load_and_width(E, DELTA[case])[0])(E))
    with jax.default_device(jax.devices("cpu")[0]):
        (P_cpu, b_cpu), g_cpu = run()
    with jax.default_device(jax.devices("gpu")[0]), caplog.at_level(logging.INFO, logger="dyna_jax"):
        (P_gpu, b_gpu), g_gpu = run()
    analyses = [r.getMessage() for r in caplog.records if r.getMessage().startswith("static analysis")]
    assert len(analyses) == 2 and all("preconditioned by jacobi" in m for m in analyses)    # vmap, grad
    assert all(next(iter(r.devices())).platform == "gpu" for r in (P_gpu, b_gpu, g_gpu))
    np.testing.assert_allclose(P_gpu, P_cpu, rtol=1e-8)
    np.testing.assert_allclose(b_gpu, b_cpu, rtol=1e-8)
    np.testing.assert_allclose(g_gpu, g_cpu, rtol=1e-8)
