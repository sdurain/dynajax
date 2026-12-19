"""The damping of a material and the damping of the whole structure (task MD8, decision
``docs/decisions/2026-12-15-no-backward-compatibility.md``, after MD2 and its decision
``docs/decisions/2026-12-15-component-damping.md``): ``setup.material(name, ..., damping_mass=, damping_stiffness=)``
damps the cells of that material, whatever its law, ``setup.damping(mass=, stiffness=, ratio=)`` the structure (no
name, no region, the values ``"damping.mass"``...), and the damping of the structure **adds** to those of the
materials, C = C_global + sum of the C of the materials.

The references are independent of the damping: the mass and the stiffness of each material by the public ``mass``
and ``stiffness`` of the structure with its materials masked outside its cells (rho or E changed on the other cells:
both are linear in them, cell by cell), summed by scipy (``masked`` of ``test_damping_regions``); central finite
differences; the C of main df18a25 (the damping of a component at its assignment, the form of MD2) for the
pin-disc, measured once by a script on both checkouts and kept as its sha256.
"""
import hashlib
import json
import logging
import pickle
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from box import box, rectangle
from dyna_jax.model import Setup
from dyna_jax.model.setup import SCHEMA
from test_damping_regions import STEEL, gap, masked

ROOT = (30.0, 1e-6)                      # (alpha, beta) of the material of the root
REST = (0.5, 2e-7)                       # of the rest
GLOBAL = (1.5, 1e-7)                     # of the whole structure


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def regions(mesh):
    root = mesh.cells_where(lambda x, y, z: x < 0.02)
    return root, np.setdiff1d(np.arange(mesh.n_cells), root)


def plate(*, root=ROOT, rest=REST, structure=None):
    """A plane-stress plate 60 x 20 mm of 6 x 2 quad4, clamped on x = 0, of two materials of steel, "root" (x < 20 mm)
    and "rest", damped by ``(alpha, beta)`` each (None: undamped), and with the damping of the whole structure
    ``structure`` (None: none). Returns the structure built and the cells of the materials."""
    mesh = rectangle(6, 2, 0.06, 0.02)
    left, right = regions(mesh)
    setup = Setup(mesh)
    setup.elements("plate", formulation="plane_stress", thickness=0.005)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    setup.initial_velocity("throw", nodes=np.arange(mesh.n_nodes), x=0.0, y=0.0)
    for name, cells, values in (("root", left, root), ("rest", right, rest)):
        damped = {} if values is None else {"damping_mass": values[0], "damping_stiffness": values[1]}
        setup.material(name, **STEEL, **damped)
        setup.assign(name, cells)
    if structure is not None:
        setup.damping(mass=structure[0], stiffness=structure[1])
    return setup.build(), {"root": left, "rest": right}


def bits(structure, lumped=False):
    return structure.damping(lumped=lumped).to_scipy().tocsr()


def same_bits(a, b) -> bool:
    return a.shape == b.shape and (a != b).nnz == 0 and np.array_equal(a.indptr, b.indptr)


# ------------------------------------------------------------------------------------------ C
def test_the_damping_of_the_structure_adds_to_the_materials():
    """C = C_global + the C of the materials: the plate of two damped materials and the damping of the structure
    against the matrices assembled by hand, alpha_g M + beta_g K + alpha_r M_r + beta_r K_r + alpha_s M_s + beta_s K_s
    (scipy on the masked materials), consistent and lumped mass: the largest entry of the difference over the largest
    of C is below 1e-14 (measured 2.2e-16); a material without a damping takes the damping of the structure alone;
    the materials without the damping of the structure are their sum alone (1e-14, measured in the same figure)."""
    structure, cells = plate(structure=GLOBAL)
    alone, _ = plate()
    assert structure.topology.damping == ("damping", "root", "rest") and alone.topology.damping == ("root", "rest")
    worst = 0.0
    for lumped in (False, True):
        M = structure.mass(lumped=lumped).to_scipy()
        K = structure.stiffness().to_scipy()
        materials = 0.0
        for name, values in (("root", ROOT), ("rest", REST)):
            Mr, Kr = masked(structure, cells[name], lumped=lumped)
            materials = materials + values[0] * Mr + values[1] * Kr
        worst = max(worst, gap(bits(structure, lumped), GLOBAL[0] * M + GLOBAL[1] * K + materials),
                    gap(bits(alone, lumped), materials))
    print(f"global + materials against the assembled matrix: {worst:.1e}")
    assert worst < 1e-14

    half, _ = plate(root=(30.0, 1e-6), rest=None, structure=GLOBAL)          # one material damped, one not
    Mr, Kr = masked(half, cells["root"])
    reference = GLOBAL[0] * half.mass().to_scipy() + GLOBAL[1] * half.stiffness().to_scipy() + 30.0 * Mr + 1e-6 * Kr
    assert gap(bits(half), reference) < 1e-14


def test_the_damping_of_the_structure_is_declared_once(caplog):
    """A second ``damping(...)`` replaces the first (one INFO line, one declaration ``damping`` in the mapping), its
    values ``"damping.mass"``, ``"damping.stiffness"`` and ``"damping.ratio"``."""
    mesh = rectangle(6, 2, 0.06, 0.02)
    setup = Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("plate", formulation="plane_stress", thickness=0.005)
    with caplog.at_level(logging.INFO, logger="dyna_jax.model.setup"):
        setup.damping(mass=1.0)
        setup.damping(stiffness=2e-6)
    assert "damping 'damping' declared again" in caplog.text
    assert [d["name"] for d in setup.to_mapping()["declarations"] if d["kind"] == "damping"] == ["damping"]
    values = setup.build().values
    assert values["damping.mass"] == 0.0 and values["damping.stiffness"] == 2e-6 and values["damping.ratio"] == 0.0


def test_the_material_validates_its_damping_whatever_its_law():
    """``damping_mass`` and ``damping_stiffness``: numbers >= 0 only (a negative one, an array and a string are
    refused at the line), named values ``"<material>.damping_mass"`` that exist only when given (an undamped material
    has none); every law takes them (isotropic, orthotropic): on a box of 2 x 1 x 1 hex8 of one material, C is alpha M
    + beta K of its matrices (1e-14 of the largest entry, measured 2.3e-16 at most)."""
    mesh = box(2, 1, 1, 0.2, 0.1, 0.1)
    setup = Setup(mesh)
    with raises(ValueError, "damping_mass= is >= 0, got -1"):
        setup.material("steel", **STEEL, damping_mass=-1.0)
    with raises(ValueError, "damping_stiffness= is a number"):
        setup.material("steel", **STEEL, damping_stiffness=np.ones(mesh.n_cells))
    with raises(TypeError, "damping_mass= is a number or an array of numbers, got '1.0'"):
        setup.material("steel", **STEEL, damping_mass="1.0")
    laws = {"isotropic_elastic": dict(STEEL),
            "orthotropic_elastic": dict(rho=2400.0, Ex=2.0e9, Ey=1.7e9, Ez=2.0e9, nu_xy=0.15, nu_yz=0.15, nu_xz=0.15,
                                        G_xy=0.8e9, G_yz=0.7e9, G_xz=0.8e9)}
    worst = 0.0
    for law, values in laws.items():
        setup = Setup(mesh)
        setup.material("m", law=law, **values, damping_mass=20.0, damping_stiffness=2e-6)
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
        structure = setup.build()
        assert structure.topology.damping == ("m",), law
        assert float(structure.values["m.damping_mass"]) == 20.0, law
        reference = 20.0 * structure.mass().to_scipy() + 2e-6 * structure.stiffness().to_scipy()
        worst = max(worst, gap(bits(structure), reference))
    print(f"C of every law against alpha M + beta K: {worst:.1e}")
    assert worst < 1e-14
    undamped = Setup(mesh)
    undamped.material("steel", **STEEL)
    assert not any(key.startswith("steel.damping") for key in undamped.build().values)
    assert undamped.build().topology.damping is None


# ------------------------------------------------------------------------------------------ the saved forms
def test_the_mapping_and_the_pickle_of_the_current_form_are_exact(tmp_path):
    """``to_mapping`` writes `SCHEMA` with the damping of each material in its values and the damping of the
    structure as the declaration ``damping``; through JSON, ``from_mapping`` gives the same mapping and the same C bit
    by bit (difference 0.0, measured), consistent and lumped; the pickle of the setup and of the structure (a box of
    two damped materials and the damping of the structure) too: the same mapping, the same topology of the dampings,
    the same C bit by bit."""
    mesh = box(4, 1, 1, 0.4, 0.05, 0.08)
    near = mesh.cells_where(lambda x, y, z: x < 0.2)
    setup = Setup(mesh)
    setup.material("near", **STEEL, damping_mass=ROOT[0], damping_stiffness=ROOT[1])
    setup.material("far", **STEEL, damping_stiffness=REST[1])
    setup.assign("near", near)
    setup.assign("far", np.setdiff1d(np.arange(mesh.n_cells), near))
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.damping(mass=GLOBAL[0], stiffness=GLOBAL[1], ratio=0.01)
    mapping = setup.to_mapping()
    assert mapping["schema"] == SCHEMA
    by_name = {d["name"]: d for d in mapping["declarations"]}
    assert by_name["near"]["values"]["damping_mass"] == ROOT[0]
    assert by_name["far"]["values"]["damping_stiffness"] == REST[1] and "damping_mass" not in by_name["far"]["values"]
    assert by_name["damping"]["values"] == {"mass": GLOBAL[0], "stiffness": GLOBAL[1], "ratio": 0.01}
    text = json.dumps(mapping)
    back = Setup.from_mapping(json.loads(text), mesh)
    assert json.dumps(back.to_mapping()) == text
    built = setup.build()
    (tmp_path / "structure.pkl").write_bytes(pickle.dumps(built))
    (tmp_path / "setup.pkl").write_bytes(pickle.dumps(setup))
    loaded = pickle.loads((tmp_path / "structure.pkl").read_bytes())
    assert pickle.loads((tmp_path / "setup.pkl").read_bytes()).to_mapping() == mapping
    for other in (back.build(), loaded):
        assert other.topology.damping == built.topology.damping == ("damping", "near", "far")
        assert other.topology.damping_slots == built.topology.damping_slots
        for lumped in (False, True):
            assert same_bits(bits(other, lumped), bits(built, lumped))


# ------------------------------------------------------------------------------------------ values
def test_the_values_are_swept_and_derived_jit_vmap_eval_shape_repr():
    """The values of a material and of the structure are leaves: u . C u has the gradients u . M_r u and u . K_r u
    in the damping_mass and damping_stiffness of each material and u . M u, u . K u in the structure's (scipy, 1e-12,
    measured 7.6e-16), ``jax.vmap`` over one value equals the loop (1e-13, measured 5.8e-17), the result passes
    ``jax.jit`` (1e-13 of the eager value, measured 0.0), ``jax.eval_shape`` and ``repr``."""
    structure, cells = plate(structure=GLOBAL)
    u = np.random.default_rng(2).standard_normal(structure.dofmap.n_free)

    def damped(values):
        return jnp.asarray(u) @ (structure.damping(values) @ jnp.asarray(u))

    keys = {"root.damping_mass": ROOT[0], "root.damping_stiffness": ROOT[1], "rest.damping_mass": REST[0],
            "rest.damping_stiffness": REST[1], "damping.mass": GLOBAL[0], "damping.stiffness": GLOBAL[1]}
    slopes = jax.grad(damped)({k: jnp.asarray(v) for k, v in keys.items()})
    worst = 0.0
    for key, slope in slopes.items():
        name, term = key.split(".")
        if name == "damping":
            M, K = structure.mass().to_scipy(), structure.stiffness().to_scipy()
        else:
            M, K = masked(structure, cells[name])
        exact = float(u @ ((M if term.endswith("mass") else K) @ u))
        worst = max(worst, abs(float(slope) - exact) / abs(exact))
    print(f"gradients of u.C.u in the six values: {worst:.1e}")
    assert worst < 1e-12
    betas = jnp.array([0.0, 1e-6, 5e-6])
    swept = jax.vmap(lambda b: damped({"root.damping_stiffness": b}))(betas)
    loop = np.array([float(damped({"root.damping_stiffness": b})) for b in betas])
    sweep_gap = float(np.abs(np.asarray(swept) - loop).max() / np.abs(loop).max())
    jitted = float(jax.jit(damped)({"damping.mass": jnp.asarray(2.0)}))
    jit_gap = abs(jitted - float(damped({"damping.mass": 2.0}))) / abs(jitted)
    print(f"vmap against the loop {sweep_gap:.1e}, jit against eager {jit_gap:.1e}")
    assert sweep_gap < 1e-13 and jit_gap < 1e-13
    shape = jax.eval_shape(lambda v: structure.damping(v), {"rest.damping_mass": jnp.asarray(1.0)})
    assert shape.values.shape == structure.damping().values.shape
    assert "SparseMatrix" in repr(structure.damping())


# ------------------------------------------------------------------------------------------ the pin-disc, case 736
#: The sha256 of the C of the pin-disc 736 of the test below in the form of main df18a25 (the damping at the
#: assignments, MD2), its csr arrays (indptr, indices as int64, data as float64), consistent mass, measured by a
#: script on both checkouts (CPU): the parts alone, and with the damping of the structure.
MAIN = {"parts": "78dd49181361467954129cdd8bc6fc7a774652d84e4d85ca9b3813602ea65541",
        "both": "74d127e77970b7676c68a694cc9f6f3fa4da61056f16706746296db2de3c68de"}


def digest(C) -> str:
    h = hashlib.sha256()
    for a in (C.indptr.astype(np.int64), C.indices.astype(np.int64), C.data.astype(np.float64)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@pytest.mark.slow
def test_the_pin_disc_c_of_the_materials_is_that_of_main():
    """The pin-disc of the thesis (case 736: ``HYTWIN_PINDISC``, its ANSYS deck, C of 337,578 free dofs, the four
    parts of the tree, the pad orthotropic, every hex8 in mean dilatation): the damping per part of notebook 13 (alpha
    350 1/s on the pad, 13 on the disc and the mass, 38 on the blade, beta 1e-6 s) in the four materials gives **the C
    of main df18a25 bit by bit**, where it was given at the four assignments (its sha256 `MAIN`, on the CPU: another
    order of the sums would change the bits, the GPU too; measured equal also for the lumped mass), alone and with the
    damping of the structure (alpha 1.5, beta 1e-7); the parts are also the sum of alpha_p M_p + beta K (M_p the mass
    with the densities of the other materials zero; 1e-13 of the largest entry, measured 3.8e-16), the structure's adds
    alpha M + beta K (1e-13, measured 1.7e-16); the gradient of u . C u in ``"disc.damping_mass"`` is u . M_disc u
    (1e-12, measured 7.8e-15) and the central finite difference of step 13 (1e-9, measured 1.1e-10: C is linear in
    it, the gap is the rounding of u . C u)."""
    import os
    from pathlib import Path

    import dyna_jax as dj
    from devices import on_the_gpu

    root = os.environ.get("HYTWIN_PINDISC")
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    deck = dj.exchange.read_deck(Path(root) / "ansys" / "model.cdb", units="m")
    mesh = dj.model.Mesh.from_deck(deck)
    tree = dj.model.ProductTree.from_deck(deck)
    parts = {"model/DISC": ("disc", 13.0), "model/LAME": ("blade", 38.0), "model/MASS": ("mass", 13.0),
             "model/PATIN": ("pad", 350.0)}
    materials = {"disc": (130e9, 0.21, 7110.0), "blade": (77e9, 0.32, 2760.0), "mass": (210e9, 0.30, 7850.0)}

    def build(structure=None):
        setup = Setup(mesh, tree)
        for part, (body, alpha) in parts.items():
            damped = {"damping_mass": alpha, "damping_stiffness": 1e-6}
            if body == "pad":
                setup.material("pad", law="orthotropic_elastic", rho=2400.0, Ex=2.0e9, Ey=1.7e9, Ez=2.0e9,
                               nu_xy=0.15 * 2.0 / 1.7, nu_yz=0.15 * 1.7 / 2.0, nu_xz=0.15, G_xy=2.0e9 / 2.3,
                               G_yz=1.7e9 / 2.3, G_xz=2.0e9 / 2.3, **damped)
            else:
                E, nu, rho = materials[body]
                setup.material(body, E=E, nu=nu, rho=rho, **damped)
            setup.assign(body, cells=part)
        setup.elements("all", integration="bbar")
        setup.displacement("clamp", "CL_DISC", x=0.0, y=0.0, z=0.0)
        if structure is not None:
            setup.damping(mass=structure[0], stiffness=structure[1])
        return setup.build()

    alone, both = build(), build(GLOBAL)
    C, C_both = bits(alone), bits(both)
    if not on_the_gpu():
        assert digest(C) == MAIN["parts"] and digest(C_both) == MAIN["both"], \
            "the C of the pin-disc is no longer that of main df18a25: measure it against main again"
    K = alone.stiffness().to_scipy().tocsr()
    names = [body for body, _ in parts.values()]
    alphas = dict(parts.values())
    reference = 1e-6 * K
    for body in names:                                      # the mass of each part: the others without rho
        density = {f"{other}.rho": 0.0 for other in names if other != body}
        reference = reference + alphas[body] * alone.mass(density).to_scipy()
    error = gap(C, reference.tocsr())
    added = gap(C_both, C + GLOBAL[0] * both.mass().to_scipy().tocsr() + GLOBAL[1] * K)
    u = jnp.asarray(np.random.default_rng(7).standard_normal(alone.dofmap.n_free))

    def damped(alpha):
        return u @ (alone.damping({"disc.damping_mass": alpha}) @ u)

    slope = float(jax.grad(damped)(jnp.asarray(13.0)))
    M_disc = alone.mass({f"{other}.rho": 0.0 for other in names if other != "disc"}).to_scipy()
    exact = float(np.asarray(u) @ (M_disc @ np.asarray(u)))
    finite = (float(damped(26.0)) - float(damped(0.0))) / 26.0
    print(f"pin-disc 736: the parts against their sum {error:.1e}, the structure's added {added:.1e}, the gradient "
          f"in disc.damping_mass against u.M_disc.u {abs(slope - exact) / abs(exact):.1e}, against the finite "
          f"difference {abs(slope - finite) / abs(finite):.1e}")
    assert error < 1e-13 and added < 1e-13
    assert abs(slope - exact) < 1e-12 * abs(exact) and abs(slope - finite) < 1e-9 * abs(finite)


# ------------------------------------------------------------------------------------------ springs and masses
def springs_plate(*, structure=GLOBAL):
    """The 6 x 2 quad4 plate with a spring ``joint`` between its nodes 3 and 10 and a point mass ``weight`` on node 5,
    the two materials "root" and "rest" damped, and the damping of the structure ``structure`` (None: none)."""
    mesh = rectangle(6, 2, 0.06, 0.02)
    left, right = regions(mesh)
    joined = mesh.with_cells("spring", np.array([[3, 10]]), element_set="JOINT")
    joined = joined.with_cells("mass", np.array([[5]]), element_set="WEIGHT")
    setup = Setup(joined)
    setup.elements("plate", cells=np.arange(mesh.n_cells), formulation="plane_stress", thickness=0.005)
    setup.elements("joint", cells="JOINT", formulation="spring", x=1e3, y=1e3)
    setup.elements("weight", cells="WEIGHT", formulation="point_mass", mass=2.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0)
    for name, cells, values in (("root", left, ROOT), ("rest", right, REST)):
        setup.material(name, **STEEL, damping_mass=values[0], damping_stiffness=values[1])
        setup.assign(name, cells)
    if structure is not None:
        setup.damping(mass=structure[0], stiffness=structure[1])
    return setup, {"root": left, "rest": right}


def test_the_damping_of_the_structure_damps_the_springs_and_the_point_masses_beside_the_materials():
    """With the damping of the structure and damped materials, the springs and point masses take the structure's
    alpha and beta (they have no material): C against alpha_g M + beta_g K (the springs and the mass included) plus
    the materials' (scipy, masked materials), consistent and lumped, 1e-14 of the largest entry (measured 2.0e-16);
    dC/dk of the spring is beta_g dK/dk (1e-14 of the largest entry of C, measured 1.1e-17); the force C v without a
    matrix is C v (lumped and consistent, 1e-12, measured 1.5e-16) as the transient takes it."""
    setup, cells = springs_plate()
    structure = setup.build()
    assert structure.topology.damping == ("damping", "root", "rest") and structure.topology.damping_global == "damping"
    errors = []
    for lumped in (False, True):
        M, K = structure.mass(lumped=lumped).to_scipy(), structure.stiffness().to_scipy()
        reference = GLOBAL[0] * M + GLOBAL[1] * K
        bare = structure.mass({"root.rho": 0.0, "rest.rho": 0.0}, lumped=lumped).to_scipy()   # the point mass alone
        for name, values in (("root", ROOT), ("rest", REST)):
            Mr, Kr = masked(structure, cells[name], lumped=lumped)
            reference = reference + values[0] * (Mr - bare) + values[1] * Kr
        errors.append(gap(bits(structure, lumped), reference))
    worst = max(errors)
    stiffer = structure.damping({"joint.x": 2e3}).to_scipy() - structure.damping().to_scipy()
    expected = GLOBAL[1] * (structure.stiffness({"joint.x": 2e3}).to_scipy() - structure.stiffness().to_scipy())
    spring = float(abs(stiffer - expected).max() / abs(structure.damping().to_scipy()).max())
    assert abs(expected).max() > 0.0
    forces = []
    v = np.random.default_rng(3).standard_normal((structure.dofmap.n_nodes, structure.dofmap.dofs_per_node))
    v = jnp.asarray(v).at[np.asarray(structure.dofmap.fixed).reshape(v.shape)].set(0.0)
    for lumped in (False, True):
        params = structure._params(None, "test")
        force = structure.dofmap.restrict(structure._damping_force(params, v, lumped=lumped))
        product = bits(structure, lumped) @ np.asarray(structure.dofmap.restrict(v))
        forces.append(float(np.abs(np.asarray(force) - product).max() / np.abs(product).max()))
    print(f"springs and masses: C {worst:.1e}, dC/dk {spring:.1e}, C v {max(forces):.1e}")
    assert worst < 1e-14 and spring < 1e-14 and max(forces) < 1e-12


def test_the_modal_ratio_of_the_structure_beside_the_rayleigh_of_the_materials():
    """``damping(ratio=)`` of the structure beside the Rayleigh of two materials, through the transient on 4 modes
    (``transient_settings(modes=4)``): the ratio changes the answer (its effect, 1e-2 of the largest entry or more,
    measured 3.2e-1)."""
    import dyna_jax as dj

    structure, _ = plate(structure=GLOBAL)
    t = jnp.linspace(0.0, 5e-4, 21)
    kick = jnp.asarray(structure.mesh.nodes[:, 0]) * 10.0
    settings = dj.analysis.transient_settings(modes=4)
    runs = {ratio: np.asarray(dj.analysis.transient_analysis(
        structure, {"throw.y": kick, "damping.ratio": ratio}, {"time": t}, settings=settings).displacement)
        for ratio in (0.0, 0.05)}
    effect = float(np.abs(runs[0.05] - runs[0.0]).max() / np.abs(runs[0.0]).max())
    print(f"ratio with materials: effect of the ratio {effect:.1e}")
    assert effect > 1e-2


def test_the_damping_of_the_structure_alone_keeps_the_global_cell_order():
    """``topology.inverse`` (the global cell order of the blocks) is not overwritten by the slots of the damping: a
    model of one block whose only damping is that of the structure keeps ``inverse`` at None, and the model without
    damping has the same (exact, measured: the build once left an empty array there, and the contact failed on it)."""
    def build(damped):
        setup = Setup(rectangle(2, 2, 1.0, 1.0))
        setup.material("steel", **STEEL)
        setup.elements("bodies", formulation="plane_strain")
        if damped:
            setup.damping(mass=1.0, stiffness=1e-6)
        return setup.build().topology
    assert build(True).inverse is None and build(False).inverse is None
