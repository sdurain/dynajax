"""Rayleigh's damping of the cells by region, step A of the plan ``docs/plans/2026-11-27-pin-disc.md`` (decision
``docs/decisions/2026-11-27-pin-disc.md``); since MD8 (decision
``docs/decisions/2026-12-15-no-backward-compatibility.md``) a region of damping is the material of its cells,
``Setup.material(name, ..., damping_mass=, damping_stiffness=)`` and ``Setup.assign(name, cells)``: C = sum over the
cells of (alpha_c M_c + beta_c K_c) assembled on the pattern of K (``Structure._damping``), its force without a matrix
(``Structure._damping_force``), the stable step of central differences at the largest damping ratio of the
materials, the transient analyses.

The references are independent of the damping: the mass and the stiffness of each region by the public ``mass`` and
``stiffness`` of the structure with its materials masked outside the region (rho zero, E doubled minus once on the
other cells: both are linear in them, cell by cell), summed by scipy; the damping of the whole model, alpha M + beta
K, from the public matrices; the modal solution of two bodies, each damped by its own region
(``scipy.linalg.eigh``); the sums over the steps of Delta u . C (v_n + v_n+1) / 2 (Delta u . C Delta u / h in
central differences) with the C of scipy; the spectral radius of the amplification matrix of central differences
with that C (``numpy.linalg.eigvals``); central finite differences.
"""
import logging
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse

import dyna_jax as dj
from box import box, rectangle
from disc import combine
from dyna_jax.analysis import _explicit
from dyna_jax.model import Mesh, Setup

#: Steel in SI units.
STEEL = {"E": 210e9, "nu": 0.3, "rho": 7850.0}
#: The soft material of the blocks with contact.
SOFT = {"E": 1e3, "nu": 0.3, "rho": 1e-3}


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def settings(**kwargs):
    return dj.analysis.transient_settings(**kwargs)


def damped(setup, name, cells, *, mass=None, stiffness=None, values=STEEL):
    """The material ``name`` of the isotropic ``values`` damped by ``mass`` (alpha, 1/s) and ``stiffness`` (beta, s;
    None: not given), assigned to ``cells``: a region of damping is the material of its cells (MD8)."""
    setup.material(name, **values, damping_mass=mass, damping_stiffness=stiffness)
    setup.assign(name, cells)


def masked(structure, cells, *, lumped=False):
    """``(M_r, K_r)``, the mass and the stiffness of the cells ``cells`` alone on the free dofs (scipy), every material
    of the structure isotropic with numbers: the mass of the structure with rho zero on its other cells, and its
    stiffness with E doubled on ``cells`` minus its stiffness (K is linear in the E of each cell; E = 0 is no material
    in plane stress), a value per cell of every material."""
    mask = np.zeros(structure.n_cells)
    mask[cells] = 1.0
    names = structure.topology.materials
    rho = {f"{m}.rho": float(structure.values[f"{m}.rho"]) * mask for m in names}
    E = {f"{m}.E": float(structure.values[f"{m}.E"]) * (1.0 + mask) for m in names}
    M = structure.mass(rho, lumped=lumped).to_scipy()
    K = structure.stiffness(E).to_scipy() - structure.stiffness().to_scipy()
    return M, K


def expected(structure, regions, values, *, lumped=False):
    """C = sum over the regions of (alpha_r M_r + beta_r K_r) by scipy, ``regions`` {name: its cells}, ``values`` {name:
    (alpha, beta)}."""
    total = 0.0
    for name, cells in regions.items():
        M, K = masked(structure, cells, lumped=lumped)
        alpha, beta = values[name]
        total = total + alpha * M + beta * K
    return total


def gap(A, B) -> float:
    """The largest entry of A - B over the largest of B (scipy sparse, kept sparse, or dense arrays)."""
    if scipy.sparse.issparse(A) or scipy.sparse.issparse(B):
        A, B = scipy.sparse.csr_matrix(A), scipy.sparse.csr_matrix(B)
        return float(abs(A - B).max() / abs(B).max())
    return float(np.abs(np.asarray(A) - np.asarray(B)).max() / np.abs(np.asarray(B)).max())


# ------------------------------------------------------------------------------------------ the models
def plate(clamp=True, velocity=None, quadratic=True):
    """A plane-stress steel plate 60 x 20 mm of 6 x 2 quad8 (quad4 without ``quadratic``; 5 mm thick), clamped on x = 0
    (``clamp``), with three
    damped materials of steel: "root" on the cells of x < 20 mm (numbers), "middle" on the element set MIDDLE (20 to 40
    mm), "rest" on the cells that they leave; with ``velocity`` [n_nodes, 2] the initial velocity "throw" of every
    node. Returns the structure and the regions {name: cells}."""
    mesh = rectangle(6, 2, 0.06, 0.02)
    mesh = mesh.with_degree(2) if quadratic else mesh
    root = mesh.cells_where(lambda x, y, z: x < 0.02)
    middle = mesh.cells_where(lambda x, y, z: (x > 0.02) & (x < 0.04))
    mesh = mesh.with_sets(element_sets={"MIDDLE": middle})
    rest = np.setdiff1d(np.arange(mesh.n_cells), np.union1d(root, middle))
    setup = Setup(mesh)
    setup.elements("plate", formulation="plane_stress", thickness=0.005)
    if clamp:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    damped(setup, "root", root, mass=30.0, stiffness=1e-6)
    damped(setup, "middle", "MIDDLE", mass=5.0, stiffness=4e-6)
    damped(setup, "rest", rest, mass=0.5, stiffness=0.0)
    if velocity is not None:
        setup.initial_velocity("throw", nodes=np.arange(mesh.n_nodes), x=velocity[:, 0], y=velocity[:, 1])
    return setup.build(), {"root": root, "middle": middle, "rest": rest}


def mixed(clamp=True):
    """A hex8 and tet4 cantilever 0.4 x 0.05 x 0.08 m (the cells beyond x = 0.2 split in tet4: two blocks), clamped on
    x = 0, with two damped materials that cross the blocks: "near" on x < 0.3 and "far" on the others. Returns the
    structure and the regions."""
    mesh = box(4, 1, 1, 0.4, 0.05, 0.08, tet_from_x=0.2)
    near = mesh.cells_where(lambda x, y, z: x < 0.3)
    setup = Setup(mesh)
    if clamp:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    damped(setup, "near", near, mass=12.0, stiffness=2e-6)
    far = np.setdiff1d(np.arange(mesh.n_cells), near)
    damped(setup, "far", far, mass=0.0, stiffness=7e-6)
    return setup.build(), {"near": near, "far": far}


MODELS = {"plate": plate, "mixed": mixed}
VALUES = {"plate": {"root": (30.0, 1e-6), "middle": (5.0, 4e-6), "rest": (0.5, 0.0)},
          "mixed": {"near": (12.0, 2e-6), "far": (0.0, 7e-6)}}


# ------------------------------------------------------------------------------------------ C against scipy
@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.slow
def test_c_is_the_sum_of_the_regions_against_scipy(model):
    """C (``_damping``, the consistent and the lumped mass) is the sum over the regions of alpha_r M_r + beta_r K_r of
    scipy, on the pattern of K, to 1e-14 of its largest entry (measured 3.0e-16 at most), with the declared values and
    with values given; the cells of the materials are numbers, an element set and the cells that the others leave (the
    plate of quad8: its blocks, its lumped HRZ masses) or two regions across two blocks of hex8 and tet4; its force
    without a matrix (``_damping_force``) on every dof is the C of the model without supports times v (1e-14); every
    cell has its slot (``damping_cells`` >= 0)."""
    structure, regions = MODELS[model]()
    free, _ = MODELS[model](clamp=False)
    assert structure.topology.damping == tuple(regions)
    index = structure.topology.damping_cells
    for k, cells in enumerate(regions.values()):
        assert np.all(index[cells] == k)
    assert np.all(index >= 0)
    other = {f"{name}.damping_{key}": 2.0 * value + 1e-7 for name, (alpha, beta) in VALUES[model].items()
             for key, value in (("mass", alpha), ("stiffness", beta))}
    changed = {name: (other[f"{name}.damping_mass"], other[f"{name}.damping_stiffness"]) for name in regions}
    v = np.random.default_rng(4).standard_normal((free.dofmap.n_nodes, free.dofmap.dofs_per_node))
    for given, values in ((None, VALUES[model]), (other, changed)):
        for lumped in (False, True):
            C = structure._damping(structure._params(given, "test"), lumped=lumped)
            assert C.pattern is structure.stiffness().pattern
            error = gap(C.to_scipy(), expected(structure, regions, values, lumped=lumped))
            print(f"{model} lumped={lumped} values={'given' if given else 'declared'}: C against scipy {error:.1e}")
            assert error < 1e-14
            whole = expected(free, regions, values, lumped=lumped)
            force = free._damping_force(free._params(given, "test"), jnp.asarray(v), lumped=lumped)
            assert gap(free.dofmap.restrict(force), whole @ free.dofmap.restrict(jnp.asarray(v))) < 1e-14


def test_the_cells_of_no_damping_are_not_damped(caplog):
    """Two damped materials and an undamped one between them: the cells of the undamped one have no damping
    (``damping_cells`` -1, said at INFO level with their count), C is the sum over the two regions alone (scipy,
    1e-14); a damped material assigned to no cell (said at WARNING level) is not among the dampings of the structure
    (its values change nothing)."""
    mesh = rectangle(6, 2, 0.06, 0.02)
    left, right = mesh.cells_where(lambda x, y, z: x < 0.02), mesh.cells_where(lambda x, y, z: x > 0.04)
    middle = mesh.cells_where(lambda x, y, z: (x > 0.02) & (x < 0.04))
    setup = Setup(mesh)
    setup.elements("plate", formulation="plane_stress", thickness=0.005)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    damped(setup, "left", left, mass=40.0)
    damped(setup, "right", right, stiffness=3e-6)
    damped(setup, "steel", middle)
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        structure = setup.build()
    assert "Setup: 4 cells are in no damping, not damped (e.g. [4, 5, 6, 7]; the damping of the structure, " \
           "setup.damping(mass=..., stiffness=...), would take them)" in caplog.text
    assert np.sum(structure.topology.damping_cells < 0) == 4
    for lumped in (False, True):
        C = structure._damping(structure._params(None, "test"), lumped=lumped)
        reference = expected(structure, {"left": left, "right": right}, {"left": (40.0, 0.0), "right": (0.0, 3e-6)},
                             lumped=lumped)
        assert gap(C.to_scipy(), reference) < 1e-14
    caplog.clear()
    setup.material("steel", **STEEL, damping_mass=1.0)                  # declared again: damped
    setup.material("nothing", **STEEL, damping_mass=9.0, damping_stiffness=9.0)
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        full = setup.build()
    assert "material 'nothing' is defined and assigned to no cell (setup.assign('nothing', cells=...)): its values " \
           "change nothing, their derivatives are zero" in caplog.text
    assert full.topology.damping == ("left", "right", "steel") and np.all(full.topology.damping_cells >= 0)
    assert "nothing.damping_mass" in full.values
    params = full._params(None, "test")
    assert gap(full._damping(full._params({"nothing.damping_mass": 1e6}, "test")).to_scipy(),
               full._damping(params).to_scipy()) == 0.0


# ------------------------------------------------------------------------------------------ one region
@pytest.mark.slow
def test_the_damping_of_the_structure_is_the_damping_of_the_whole_model():
    """The damping of the structure, ``damping(mass=, stiffness=)``, is C = alpha M + beta K (the public matrices,
    1e-15; its two numbers, no field per cell: ``damping_cells`` None), and so is the damping of the one material of
    every cell, bit for bit (C and a transient). Two damped materials of the same values that cover every cell (the
    per-cell path) give the same C to 1e-15 (measured
    1.5e-16), the same stable step of central differences and the same motion, in generalized-alpha (consistent mass)
    and in central differences (lumped), to 1e-12 (measured 2.5e-16 and 5.0e-16). The pre-region code of main gives the
    damping of one region bit for bit (measured on 22 quantities of the beam and of a block with contact by a script on
    both checkouts, decision ``docs/decisions/2026-11-27-pin-disc.md``)."""
    mesh = box(4, 1, 1, 0.4, 0.05, 0.08)
    near = mesh.cells_where(lambda x, y, z: x < 0.2)

    def beam(how):
        setup = Setup(mesh)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
        setup.force("tip", nodes="x1", z=-1000.0, total=True)
        if how == "global":
            setup.material("steel", **STEEL)
            setup.damping(mass=20.0, stiffness=2e-6)
        elif how == "every cell":
            setup.material("steel", **STEEL, damping_mass=20.0, damping_stiffness=2e-6)
        else:
            damped(setup, "near", near, mass=20.0, stiffness=2e-6)
            damped(setup, "far", np.setdiff1d(np.arange(mesh.n_cells), near), mass=20.0, stiffness=2e-6)
        return setup.build()

    one, every, two = beam("global"), beam("every cell"), beam("two")
    assert one.topology.damping == ("damping",) and one.topology.damping_cells is None
    assert every.topology.damping_cells is None and two.topology.damping_cells is not None
    for lumped in (False, True):
        C = one._damping(one._params(None, "test"), lumped=lumped)
        plain = 20.0 * one.mass(lumped=lumped).to_scipy() + 2e-6 * one.stiffness().to_scipy()
        assert gap(C.to_scipy(), plain) < 1e-15
        assert np.array_equal(np.asarray(C.values),
                              np.asarray(every._damping(every._params(None, "test"), lumped=lumped).values))
        assert gap(two._damping(two._params(None, "test"), lumped=lumped).to_scipy(), C.to_scipy()) < 1e-15
        steps = [float(_explicit._stable_step(s, s._params(None, "test"), lumped=lumped)) for s in (one, two)]
        assert steps[0] == steps[1]
    t = jnp.linspace(0.0, 2e-3, 41)
    for scheme in ("generalized-alpha", "central-difference"):
        runs = [dj.analysis.transient_analysis(s, None, {"time": t}, settings=settings(scheme=scheme))
                for s in (one, every, two)]
        assert np.array_equal(np.asarray(runs[0].displacement), np.asarray(runs[1].displacement))
        error = gap(runs[2].displacement, runs[0].displacement)
        print(f"{scheme}: two materials of the same values against one {error:.1e}")
        assert error < 1e-12
        for key in ("damping", "kinetic", "strain"):
            assert gap(runs[2].energy[key], runs[0].energy[key]) < 1e-12


# ------------------------------------------------------------------------------------------ two bodies
def two_bodies(quadratic=True):
    """Two plane-stress steel cantilevers in one mesh, without a common node: "a" 100 x 10 mm and "b" 70 x 10 mm (10 x
    1 quad8 each, quad4 without ``quadratic``; 1 mm thick), clamped on x = 0; "a" of the material "da" damped by its
    mass only (alpha 300 1/s), "b" of "db" by its stiffness only (beta 2e-6 s), its element sets as the regions."""
    a, b = rectangle(10, 1, 0.1, 0.01), rectangle(10, 1, 0.07, 0.01, origin=(0.0, 0.05))
    a, b = (m.with_degree(2) if quadratic else m for m in (a, b))
    mesh = combine({"a": a, "b": b})
    setup = Setup(mesh)
    setup.elements("plates", formulation="plane_stress", thickness=0.001)
    setup.displacement("clamp", nodes=["a.x0", "b.x0"], x=0.0, y=0.0)
    setup.initial_velocity("throw", nodes=np.arange(mesh.n_nodes), x=0.0, y=0.0)
    damped(setup, "da", "a", mass=300.0)
    damped(setup, "db", "b", stiffness=2e-6)
    return mesh, setup.build()


@pytest.mark.slow
def test_two_bodies_decay_each_by_its_own_damping():
    """Two cantilevers, each its own damping region, thrown in their first modes (``Setup.initial_velocity``): each
    mode the damped oscillator of its own ratio, xi_a = alpha / (2 w_a) and xi_b = beta w_b / 2, e^(-xi w t) q0' / w_d
    sin(w_d t) (the modes of scipy's eigh on K and M: C is diagonal in them, each body proportional); generalized-alpha
    at rho_inf = 1 converges to it at order 2 (measured 2.00 and 2.00; 2.0e-3 after three periods of the slower mode
    at 800 steps: 3e-3) and its energy balance is exact (1e-12 of the start); the energy dissipated by each body, from
    the modal solution, sums to that of the analysis (1e-2)."""
    mesh, structure = two_bodies()
    K = np.asarray(structure.stiffness().todense())
    M = np.asarray(structure.mass().todense())
    w2, phi = scipy.linalg.eigh(K, M)
    in_a = np.asarray(structure.dofmap.restrict(jnp.asarray(
        np.repeat(np.isin(np.arange(mesh.n_nodes), mesh.node_sets["a"])[:, None], 2, axis=1).astype(float)))) > 0
    weight = np.abs(phi[in_a]).sum(axis=0) / np.abs(phi).sum(axis=0)
    first = [int(np.flatnonzero(weight > 0.999)[0]), int(np.flatnonzero(weight < 0.001)[0])]   # of a, of b
    w = np.sqrt(w2[first])
    xi = np.array([300.0 / (2 * w[0]), 2e-6 * w[1] / 2])
    wd = w * np.sqrt(1 - xi**2)
    modes = phi[:, first]
    v0 = modes @ np.array([0.3, 0.2]) / np.abs(modes).max()
    p0 = modes.T @ M @ v0
    field = np.asarray(structure.dofmap.expand(jnp.asarray(v0)))
    values = {"throw.x": field[:, 0], "throw.y": field[:, 1]}
    t = np.linspace(0.0, 3 * 2 * np.pi / w.min(), 201)
    exact = (np.exp(-xi * w * t[:, None]) * p0 / wd * np.sin(wd * t[:, None])) @ modes.T
    errors = []
    for substeps in (1, 2, 4):
        result = dj.analysis.transient_analysis(structure, values, {"time": t},
                                                settings=settings(rho_inf=1.0, substeps=substeps))
        got = np.asarray(jax.vmap(structure.dofmap.restrict)(result.displacement))
        errors.append(float(np.abs(got - exact).max() / np.abs(exact).max()))
        energy = {key: np.asarray(value) for key, value in result.energy.items()}
        start = energy["kinetic"][0] + energy["strain"][0]
        np.testing.assert_allclose(energy["kinetic"] + energy["strain"] + energy["damping"], start, rtol=1e-12)
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(f"two bodies: errors {errors}, orders {orders}, xi {xi}")
    assert np.all((orders > 1.9) & (orders < 2.1)) and errors[-1] < 3e-3
    kinetic = 0.5 * (p0 ** 2)                               # the energy of each mode at the start: its velocity
    lost = kinetic * (1 - np.exp(-2 * xi * w * t[-1]))      # the damped oscillator: the envelope of its energy
    assert abs(energy["damping"][-1] / lost.sum() - 1.0) < 1e-2


# ------------------------------------------------------------------------------------------ the energy
@pytest.mark.slow
def test_the_energy_dissipated_by_the_regions_is_that_of_their_c():
    """The plate of three regions thrown by a smooth initial velocity, without load: the energy dissipated by the
    damping of the analysis (``energy["damping"]``) is the sum over the steps of Delta u . C (v_n + v_n+1) / 2 with the
    C of scipy (generalized-alpha, one step per instant, consistent mass: 1e-12 of the start, measured 5.7e-14), the
    balance exact at rho_inf = 1 (1e-12); in central differences (lumped, instants closer than the stable step: one step
    each) the sum of Delta u . C Delta u / h with the lumped C of scipy (1e-12, measured 1.2e-16); both dissipate (0.23
    and 0.086 of the start; the rest of the scheme of central differences 2.3e-3 of it: 1e-2)."""
    for lumped, scheme in ((False, "generalized-alpha"), (True, "central-difference")):
        probe, _ = plate(quadratic=not lumped)             # central differences take the linear cells
        x = np.asarray(probe.mesh.nodes[:, 0]) / 0.06
        v0 = np.stack([0.02 * x, x**2], axis=1)              # a smooth bending and stretching, 1 m/s at the tip
        thrown, regions = plate(velocity=v0, quadratic=not lumped)
        free = thrown.dofmap
        C = expected(thrown, regions, VALUES["plate"], lumped=lumped)
        step = float(_explicit._stable_step(thrown, thrown._params(None, "test"), lumped=True))
        t = np.linspace(0.0, 2e-4, 81) if not lumped else np.arange(81) * 0.95 * step
        options = settings(rho_inf=1.0) if not lumped else settings(scheme=scheme)
        result = dj.analysis.transient_analysis(thrown, None, {"time": t}, settings=options)
        if lumped:
            assert result.steps.tolist() == [0] + [1] * 80
        u = np.asarray(jax.vmap(free.restrict)(result.displacement))
        v = np.asarray(jax.vmap(free.restrict)(result.velocity))
        du = np.diff(u, axis=0)
        if lumped:
            parts = np.einsum("ki,ki->k", du, (C @ du.T).T) / np.diff(t)
        else:
            parts = np.einsum("ki,ki->k", du, (C @ (0.5 * (v[1:] + v[:-1])).T).T)
        dissipated = np.concatenate([[0.0], np.cumsum(parts)])
        energy = {key: np.asarray(value) for key, value in result.energy.items()}
        start = energy["kinetic"][0] + energy["strain"][0]
        error = float(np.abs(energy["damping"] - dissipated).max() / start)
        print(f"{scheme}: the dissipated energy against scipy {error:.1e}, {energy['damping'][-1] / start:.3f} of "
              f"the start, rest {np.abs(energy['numerical']).max() / start:.1e}")
        assert error < 1e-12 and energy["damping"][-1] > 0.05 * start
        if not lumped:
            np.testing.assert_allclose(energy["kinetic"] + energy["strain"] + energy["damping"], start, rtol=1e-12)
        else:
            assert np.abs(energy["numerical"]).max() < 1e-2 * start


@pytest.mark.slow
def test_the_energy_with_contact_and_regions():
    """A block pressed on a rigid floor with friction (generalized-alpha, the step of the statics with the affine term
    (c_a M + c_v C) / c_u, C of the regions), its bottom cells and its top cells in two regions: the energy dissipated
    by the damping is the sum over the steps of Delta u . C (v_n + v_n+1) / 2 with the C of scipy on every dof (the
    held dofs of the press move; 1e-10 of the work, measured 7e-19) and the balance closes to the rest of the scheme
    and of the contact (below 1e-3)."""
    mesh = rectangle(8, 4, 1.0, 0.5)
    bottom = mesh.cells_where(lambda x, y, z: y < 0.25)
    top = np.setdiff1d(np.arange(mesh.n_cells), bottom)
    setup = Setup(mesh)
    setup.elements("block", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
    setup.contact("touch", slave="y0", master="floor", friction=0.3)
    damped(setup, "bottom", bottom, mass=5.0, stiffness=1e-3, values=SOFT)
    damped(setup, "top", top, mass=1.0, stiffness=1e-4, values=SOFT)
    structure = setup.build()
    loose = Setup(mesh)                                      # the same cells without supports: C on every dof
    loose.material("steel", **SOFT)
    loose.elements("block", formulation="plane_strain")
    whole = loose.build()
    C = expected(whole, {"bottom": bottom, "top": top}, {"bottom": (5.0, 1e-3), "top": (1.0, 1e-4)})
    t = np.linspace(0.0, 0.2, 41)
    path = {"time": t, "press.y": -1e-3 * np.minimum(t / 0.1, 1.0)}
    result = dj.analysis.transient_analysis(structure, None, path)
    every = whole.dofmap                                     # every dof free: the held ones that move included
    u = np.asarray(jax.vmap(every.restrict)(result.displacement))
    v = np.asarray(jax.vmap(every.restrict)(result.velocity))
    parts = np.einsum("ki,ki->k", np.diff(u, axis=0), (C @ (0.5 * (v[1:] + v[:-1])).T).T)
    dissipated = np.concatenate([[0.0], np.cumsum(parts)])
    energy = {key: np.asarray(value) for key, value in result.energy.items()}
    scale = np.abs(energy["external"]).max()
    error = float(np.abs(energy["damping"] - dissipated).max() / scale)
    print(f"contact: the dissipated energy against scipy {error:.1e}, {energy['damping'][-1] / scale:.3f} of the work,"
          f" rest {np.abs(energy['numerical']).max() / scale:.1e}")
    assert error < 1e-10 and energy["damping"][-1] > 0.0
    assert np.abs(energy["numerical"]).max() < 1e-3 * scale


# ------------------------------------------------------------------------------------------ vmap and grad
@pytest.mark.slow
def test_vmap_and_grad_over_the_values_of_each_region():
    """The values of each region are leaves: u . C u (consistent and lumped) has the gradients u . M_r u and u . K_r u
    in the alpha and the beta of each region (scipy, 1e-12) and ``jax.vmap`` over one beta equals the loop; through
    the transient (the two cantilevers, generalized-alpha), the gradient of the energy at the end in the alpha of "a"
    and the beta of "b" equals central finite differences (1e-6), and ``jax.vmap`` over the beta of "b" the loop
    (1e-11, measured 4e-13), as central differences with their stable step traced per case (each case its own number
    of steps)."""
    structure, regions = plate()
    u = jnp.asarray(np.random.default_rng(2).standard_normal(structure.dofmap.n_free))
    for lumped in (False, True):
        def product(values):
            return u @ (structure._damping(structure._params(values, "test"), lumped=lumped) @ u)

        keys = {f"{name}.damping_{key}": value for name, (alpha, beta) in VALUES["plate"].items()
                for key, value in (("mass", alpha), ("stiffness", beta))}
        slopes = jax.grad(product)({k: jnp.asarray(v) for k, v in keys.items()})
        for name, cells in regions.items():
            M, K = masked(structure, cells, lumped=lumped)
            un = np.asarray(u)
            assert float(slopes[f"{name}.damping_mass"]) == pytest.approx(float(un @ (M @ un)), rel=1e-12)
            assert float(slopes[f"{name}.damping_stiffness"]) == pytest.approx(float(un @ (K @ un)), rel=1e-12)
        betas = jnp.array([0.0, 1e-6, 5e-6])
        swept = jax.vmap(lambda b: product({"middle.damping_stiffness": b}))(betas)
        np.testing.assert_allclose(np.asarray(swept), [float(product({"middle.damping_stiffness": b}))
                                                       for b in betas], rtol=1e-13)

    t = jnp.linspace(0.0, 5e-4, 21)
    quadratic = two_bodies()[1]

    def energy(values, scheme="generalized-alpha", bodies=quadratic):
        lift = jnp.asarray(bodies.mesh.nodes[:, 0]) * 10.0
        result = dj.analysis.transient_analysis(bodies, {"throw.y": lift, **values}, {"time": t},
                                                settings=settings(scheme=scheme))
        return result.energy["kinetic"][-1] + result.energy["strain"][-1]

    point = {"da.damping_mass": jnp.asarray(300.0), "db.damping_stiffness": jnp.asarray(2e-6)}
    slopes = jax.grad(energy)(point)
    for key, h in (("da.damping_mass", 1.0), ("db.damping_stiffness", 1e-8)):
        up, down = (float(energy({**point, key: point[key] + s * h})) for s in (1.0, -1.0))
        print(f"{key}: grad {float(slopes[key]):.6e}, finite differences {(up - down) / (2 * h):.6e}")
        assert float(slopes[key]) == pytest.approx((up - down) / (2 * h), rel=1e-6)
    betas = jnp.array([1e-6, 2e-6, 8e-6])
    linear = two_bodies(quadratic=False)[1]                  # central differences take the linear cells
    for scheme, bodies in (("generalized-alpha", quadratic), ("central-difference", linear)):
        swept = jax.vmap(lambda b: energy({"db.damping_stiffness": b}, scheme, bodies))(betas)
        loop = [float(energy({"db.damping_stiffness": b}, scheme, bodies)) for b in betas]
        np.testing.assert_allclose(np.asarray(swept), loop, rtol=1e-11)


# ------------------------------------------------------------------------------------------ the stable step
def amplification(K, M, C, h):
    """The amplification matrix of central differences on (u_n+1, v_n+1/2): v_n+3/2 = v_n+1/2 - h M^-1 (K u_n+1 +
    C v_n+1/2), u_n+2 = u_n+1 + h v_n+3/2 (M diagonal)."""
    Mi = np.diag(1.0 / np.diag(M))
    n = K.shape[0]
    V = np.hstack([-h * Mi @ K, np.eye(n) - h * Mi @ C])
    U = np.hstack([np.eye(n), np.zeros((n, n))]) + h * V
    return np.vstack([U, V])


def radius(K, M, C, h) -> float:
    return float(np.abs(np.linalg.eigvals(amplification(K, M, C, h))).max())


def test_the_stable_step_takes_the_largest_damping_ratio():
    """A plane-strain strip whose first column of cells is 20 times thinner (its highest frequencies there), damped
    there by beta = 2 / omega (critically at Irons' bound omega) and elsewhere by alpha alone: the automatic step is
    0.9 x 2 / omega (sqrt(1 + xi^2) - xi) at the largest ratio xi of the regions (that of the thin cells), and central
    differences are stable at that bound (the spectral radius of their amplification matrix with the lumped M and C of
    the regions, measured 1 - 8.4e-7: <= 1 + 1e-10), whereas the step of the ratio of the other region, 2 / omega
    (sqrt(1 + xi_r^2) - xi_r), is not (2.61: > 1.01); the room of the contact springs (``_room``) at that bound is zero
    (1e-9 of Irons' bound): the smallest over the regions."""
    nx = 8
    mesh = rectangle(nx, 1, 0.08, 0.01)
    edges = np.concatenate([[0.0], 0.0005 + np.arange(nx) * 0.01])           # the first cell 0.5 mm, the others 10
    x = np.asarray(mesh.nodes[:, 0])
    nodes = np.array(mesh.nodes)
    nodes[:, 0] = edges[np.rint(x / 0.01).astype(int)]
    mesh = Mesh(nodes, mesh.cells, mesh.node_sets)
    thin = mesh.cells_where(lambda x, y, z: x < 0.0005)
    setup = Setup(mesh)
    setup.elements("strip", formulation="plane_strain")
    setup.displacement("clamp", nodes="x1", x=0.0, y=0.0)
    damped(setup, "thin", thin, stiffness=1.0)                               # replaced below by 2 / omega
    damped(setup, "rest", np.setdiff1d(np.arange(mesh.n_cells), thin), mass=50.0)
    probe = setup.build()
    params = probe._params(None, "test")
    omega = float(_explicit._highest(probe, params, lumped=True))
    beta = 2.0 / omega
    structure = probe
    params = structure._params({"thin.damping_stiffness": beta}, "test")
    step = float(_explicit._stable_step(structure, params, lumped=True))
    ratios = {"thin": beta * omega / 2, "rest": 50.0 / (2 * omega)}
    largest = max(ratios.values())
    assert largest == ratios["thin"] == pytest.approx(1.0, rel=1e-12)
    bound = 2.0 / omega * (np.sqrt(1.0 + largest**2) - largest)
    assert step == pytest.approx(_explicit.SAFETY * bound, rel=1e-14)
    K = np.asarray(structure.stiffness().todense())
    M = np.asarray(structure.mass(lumped=True).todense())
    C = np.asarray(structure._damping(params, lumped=True).todense())
    at_bound = radius(K, M, C, bound)
    other = 2.0 / omega * (np.sqrt(1.0 + ratios["rest"] ** 2) - ratios["rest"])
    beyond = radius(K, M, C, other)
    print(f"the spectral radius at the bound {at_bound:.12f}, at the step of the other region {beyond:.4f}")
    assert at_bound <= 1.0 + 1e-10 and beyond > 1.01
    room = float(_explicit._room(structure, params, bound))
    assert abs(room) < 1e-9 * omega**2


def test_the_warning_of_a_contact_without_damping_of_the_stiffness_by_region(caplog):
    """Central differences with contact (``_explicit._undamped``): no WARNING when the cells of the contact have a
    damping of the stiffness, whatever the others; the WARNING (with its beta) when they have none, even if other
    materials have one, naming the material of zero stiffness, or the count of the cells of the contact in no damping;
    with a traced beta, silent when it is that of the cells of the contact, not when it is another's; in large sliding
    the cells of the whole master surface count (the pairs found again along it), in small sliding those of the pairs
    of the build."""
    mesh = rectangle(8, 4, 1.0, 0.5)
    bottom = mesh.cells_where(lambda x, y, z: y < 0.2)
    top = np.setdiff1d(np.arange(mesh.n_cells), bottom)

    def block(near, far):
        setup = Setup(mesh)
        setup.elements("block", formulation="plane_strain")
        setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
        setup.rigid("floor", point=(0.0, 0.0), normal=(0.0, 1.0))
        setup.contact("touch", slave="y0", master="floor", friction=0.3)
        damped(setup, "bottom", bottom, stiffness=near, values=SOFT)          # None: an undamped material
        damped(setup, "top", top, stiffness=far, values=SOFT)
        return setup.build()

    explicit = settings(scheme="central-difference")

    def warnings(structure, values=None):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="dyna_jax.analysis.transient"):
            _explicit._undamped(structure, structure._params(values, "test"), explicit, {})
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]

    for near, far, warned in ((1e-4, 0.0, False), (0.0, 1e-4, True), (1e-4, 1e-4, False)):
        messages = warnings(block(near, far))
        assert bool(messages) == warned, (near, far, messages)
    message, = warnings(block(0.0, 1e-4))
    assert "no damping of the stiffness" in message and "; damping_stiffness=beta in the material 'bottom', with " \
        "beta = " in message and " s = 2 / omega_max" in message
    message, = warnings(block(None, 1e-4))
    assert "damping_stiffness=beta in the materials of the 8 cells of the contacts in no damping (or " \
           "Setup.damping(stiffness=beta) for the whole structure), with beta = " in message  # 8 cells
    zero = block(0.0, 1e-4)

    def traced(key):
        def run(beta):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="dyna_jax.analysis.transient"):
                _explicit._undamped(zero, zero._params({key: beta}, "test"), explicit, {})
            return beta
        jax.jit(run)(1e-4 if key == "top.damping_stiffness" else 0.0)
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]

    assert not traced("bottom.damping_stiffness")            # the beta of the contact unknown at the trace
    assert len(traced("top.damping_stiffness")) == 1         # another's: the contact's is a concrete 0

    base = rectangle(8, 2, 1.0, 0.2)
    slider = rectangle(2, 1, 0.25, 0.1, origin=(0.0, 0.2001))
    two = combine({"base": base, "slider": slider})
    near = two.cells_where(lambda x, y, z: (y < 0.2) & (x < 0.25))
    far = two.cells_where(lambda x, y, z: (y < 0.2) & (x > 0.25))

    def sliding(kind):
        setup = Setup(two)
        setup.elements("bodies", formulation="plane_strain")
        setup.displacement("ground", nodes="base.y0", x=0.0, y=0.0)
        setup.contact("touch", slave="slider.y0", master="base.y1", friction=0.3, sliding=kind)
        damped(setup, "slider", "slider", stiffness=1e-4, values=SOFT)
        damped(setup, "near", near, stiffness=1e-4, values=SOFT)
        damped(setup, "far", far, stiffness=0.0, values=SOFT)
        return setup.build()

    assert not warnings(sliding("small"))
    message, = warnings(sliding("large"))
    assert "damping_stiffness=beta in the material 'far'" in message


# ------------------------------------------------------------------------------------------ the pin-disc
@pytest.mark.slow
def test_the_dampings_of_the_pin_disc_by_the_parts_of_its_deck():
    """The pin-disc of the author's thesis (``pin_disc/frein.cdb`` of HYTWIN_USECASES: 97,872 hex8 on 119,186 nodes, the
    four parts of the tree of the deck), a damping per part in the material assigned to its path (alpha 350 1/s on the
    pad, 13 on the disc and the mass, 38 on the blade, beta 1e-6 s; the pad isotropic here): C is the sum over the
    parts of alpha_r M_r + beta K (scipy, 1e-13 of its largest entry); the blade shares 609 nodes with the pad and 693
    with the mass, the pad and the mass none, the disc none; on the rows of the nodes of one body only, C is the alpha
    M + beta K of that body (1e-13), and the blade cells at an interface give their nodes 38 M_ij whatever the alpha of
    the body across (the decision: per cell, not dof-wise)."""
    import os
    from pathlib import Path

    root = os.environ.get("HYTWIN_USECASES")
    path = Path(root or "") / "pin_disc" / "frein.cdb"
    if not root or not path.is_file():
        pytest.skip("real data absent: set HYTWIN_USECASES to the folder holding pin_disc/frein.cdb")
    deck = dj.exchange.read_deck(path, units="m")
    mesh, tree = Mesh.from_deck(deck), dj.model.ProductTree.from_deck(deck)
    paths = {p.rsplit("/", 1)[-1]: p for p in tree.paths("part")}
    bodies = {"DISC": (130e9, 0.21, 7110.0, 13.0), "LAME": (77e9, 0.32, 2760.0, 38.0),
              "MASS": (210e9, 0.3, 7850.0, 13.0), "PATIN": (2.0e9, 0.15, 2400.0, 350.0)}
    setup = Setup(mesh, tree)
    for body, (E, nu, rho, alpha) in bodies.items():
        setup.material(body.lower(), E=E, nu=nu, rho=rho, damping_mass=alpha, damping_stiffness=1e-6)
        setup.assign(body.lower(), cells=paths[body])
    structure = setup.build()
    assert structure.topology.damping == tuple(b.lower() for b in bodies)
    C = structure._damping(structure._params(None, "test")).to_scipy().tocsr()
    K = structure.stiffness().to_scipy().tocsr()
    cells = {body: tree.cells(paths[body], mesh) for body in bodies}
    reference = 1e-6 * K
    for body, (E, nu, rho, alpha) in bodies.items():          # the mass of each part: the others without rho
        density = {f"{b.lower()}.rho": (rho if b == body else 0.0) for b, (_, _, rho, _) in bodies.items()}
        reference = reference + alpha * structure.mass(density).to_scipy()
    error = gap(C, reference.tocsr())
    nodes = {body: mesh.nodes_of(c) for body, c in cells.items()}
    shared = {pair: np.intersect1d(nodes[pair[0]], nodes[pair[1]]).size
              for pair in (("LAME", "PATIN"), ("LAME", "MASS"), ("PATIN", "MASS"), ("DISC", "LAME"))}
    print(f"the pin-disc: C against the sum of the parts {error:.1e}, shared nodes {shared}")
    assert error < 1e-13
    assert shared == {("LAME", "PATIN"): 609, ("LAME", "MASS"): 693, ("PATIN", "MASS"): 0, ("DISC", "LAME"): 0}
    M = structure.mass().to_scipy().tocsr()
    others = {body: np.setdiff1d(nodes[body], np.concatenate([nodes[b] for b in bodies if b != body]))
              for body in bodies}
    for body, (_, _, _, alpha) in bodies.items():
        rows = (3 * others[body][:, None] + np.arange(3)).ravel()
        assert gap(C[rows], alpha * M[rows] + 1e-6 * K[rows]) < 1e-13, body
    dofs = lambda n: (3 * n[:, None] + np.arange(3)).ravel()
    pad, blade = dofs(np.intersect1d(nodes["LAME"], nodes["PATIN"])), dofs(others["LAME"])
    coupling = C[pad][:, blade]                  # an interface node and a blade node: blade cells only, 38 M_ij
    assert coupling.nnz > 0
    assert gap(coupling, 38.0 * M[pad][:, blade] + 1e-6 * K[pad][:, blade]) < 1e-13
