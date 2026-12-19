"""The cases of the NAFEMS benchmarks (LE1, LE10, FV32, FV41, FV52, 21T, the Hertz contact of R0094 n. 1) and of the
thick plate in 3D elasticity against the exact frequencies of Rayleigh-Lamb (`oracle/lamb_plate.py`).

Only the published reference values are quoted, with their source (`verification.registry.SOURCES`); the geometries
are described by their data and meshed by `meshes/benchmarks.py`, the meshes are ours. Units: m and MPa for LE1 and
LE10, SI (Pa, kg/m3) for the dynamics, mm and MPa for the roller.

Device: the device of JAX (``JAX_PLATFORMS``). Statics and transients take ``preconditioner="auto"`` (factorization on
the CPU, Jacobi on the GPU); the modes take the dense method on the GPU when the free dofs are at most
``dj.analysis.DENSE_LIMIT`` (Lanczos on the host otherwise, and on the CPU); the contact by Lagrange multipliers
stays on the CPU (it is refused elsewhere).
"""
from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

_ROOT = Path(__file__).resolve().parents[1]
for _folder in ("meshes", "oracle"):
    if str(_ROOT / _folder) not in sys.path:
        sys.path.insert(0, str(_ROOT / _folder))

import dyna_jax as dj                                    # noqa: E402
from benchmarks import elliptic_membrane, elliptic_plate, tapered_membrane   # noqa: E402
from box import box, rectangle                           # noqa: E402
from disc import block, combine, disc                    # noqa: E402

from verification.registry import Case, Level, Reference   # noqa: E402

STEEL = dict(E=200e9, nu=0.3, rho=8000.0)                # FV32, FV41, FV52, 21T, the plate


def _modes(structure, n_modes: int):
    """The ``n_modes`` lowest frequencies (Hz) of the structure: dense on the GPU up to `DENSE_LIMIT` free dofs,
    Lanczos (ARPACK on the host) otherwise."""
    K, M = structure.stiffness(), structure.mass()
    on_gpu = next(iter(jnp.zeros(()).devices())).platform == "gpu"            # the default device in force
    dense = on_gpu and K.shape[0] <= dj.analysis.DENSE_LIMIT
    settings = dj.analysis.modal_settings(method="dense" if dense else "lanczos")
    return np.asarray(dj.analysis.modal_analysis(K, M, n_modes, settings=settings).frequencies)


def _unique(mesh, name, predicate) -> int:
    """The index of the one node of ``mesh`` where ``predicate(x, y, z)`` holds."""
    found = mesh.nodes_where(predicate)
    if len(found) != 1:
        raise ValueError(f"{name}: expected one node, found {len(found)}")
    return int(found[0])


# ---------------------------------------------------------------------------------------------------- LE1 and LE10
def _le1(level):
    p = level.params
    mesh = elliptic_membrane(p["n_angle"], p["n_radial"], p["cell"])
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210000.0, nu=0.3)
    setup.elements("membrane", formulation="plane_stress", thickness=0.1)
    setup.displacement("symmetry_x", nodes="x0", x=0.0)
    setup.displacement("symmetry_y", nodes="y0", y=0.0)
    setup.pressure("traction", facets="outer", p=-10.0)           # p > 0 towards the matter: a suction is a traction
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    d = int(mesh.node_sets["D"][0])
    return {"sigma_yy_D": float(structure.stress_state(result.displacement).stress[d, 1, 1])}


def _le10(level):
    p = level.params
    mesh = elliptic_plate(p["n_angle"], p["n_radial"], p["n_thick"])
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210000.0, nu=0.3)
    setup.displacement("symmetry_x", nodes="x0", x=0.0)
    setup.displacement("symmetry_y", nodes="y0", y=0.0)
    setup.displacement("support", nodes="outer", x=0.0, y=0.0)
    setup.displacement("mid_plane", nodes="outer_mid", z=0.0)
    setup.pressure("load", facets="top", p=1.0)
    structure = setup.build()
    result = dj.analysis.static_analysis(structure)
    d = int(mesh.node_sets["D"][0])
    return {"sigma_yy_D": float(structure.stress_state(result.displacement).stress[d, 1, 1])}


# ---------------------------------------------------------------------------------------------------- FV32, 41, 52
FV32_REF = (44.623, 130.03, 162.70, 246.05, 379.90, 391.44)
FV41_REF = (243.53, 377.41, 394.11, 397.72, 405.28)


def _fv32(level):
    p = level.params
    mesh = tapered_membrane(p["nx"], p["ny"])
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("membrane", formulation="plane_stress", thickness=0.05)
    setup.displacement("clamp", nodes="clamp", x=0.0, y=0.0)
    f = _modes(setup.build(), len(FV32_REF) + 2)
    return {f"f{i + 1}": float(f[i]) for i in range(len(FV32_REF))}


def _fv41(level):
    p = level.params
    mesh = rectangle(p["nr"], p["nz"], 0.4, 10.0, origin=(1.8, -5.0)).with_degree(2)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.elements("ring", formulation="axisymmetric")
    f = _modes(setup.build(), len(FV41_REF) + 3)
    return {"rigid": float(f[0])} | {f"f{i + 1}": float(f[i + 1]) for i in range(len(FV41_REF))}


FV52_IN_PLANE = 8                                          # the 8th mode (index 7), in the plane of the plate
FV52_FLEXURE = {4: 45.897, 5: 109.44, 6: 109.44, 7: 167.89, 9: 206.19, 10: 206.19}


def _fv52(level):
    p = level.params
    mesh = box(p["n"], p["n"], p["nz"], 10.0, 10.0, 1.0, origin=(-5.0, -5.0, -0.5)).with_degree(2)
    edges = mesh.nodes_where(lambda x, y, z: (abs(z + 0.5) < 1e-9) & ((abs(abs(x) - 5.0) < 1e-9)
                                                                          | (abs(abs(y) - 5.0) < 1e-9)))
    setup = dj.model.Setup(mesh.with_sets({"edges": edges}))
    setup.material("steel", **STEEL)
    setup.displacement("support", nodes="edges", z=0.0)
    f = _modes(setup.build(), 12)
    out = {f"rigid{i + 1}": float(f[i]) for i in range(3)}
    return out | {f"mode{i}": float(f[i - 1]) for i in range(4, 11)}


# ---------------------------------------------------------------------------------------------------- the plate
PLATE_A, PLATE_H = 10.0, 1.0
#: the 13 lowest frequencies (Hz) of `oracle/lamb_plate.py` for E = 200 GPa, nu = 0.3, rho = 8000, written down because
#: the oracle costs 1.4 s (tests/test_benchmark_meshes.py checks them against it to 1e-6)
PLATE_EXACT = (45.971212, 109.856862, 109.856862, 155.043418, 155.043418, 168.819294, 205.864612, 205.864612,
               219.264505, 258.559886, 258.559886, 310.086836, 310.086836)


def _navier_plate(n: int, nz: int):
    """The plate 10 x 10 x 1 with the supports of Navier on the lateral faces: u_y = u_z = 0 at x = +-5, u_x = u_z = 0
    at y = +-5, and its mesh."""
    mesh = box(n, n, nz, PLATE_A, PLATE_A, PLATE_H, origin=(-5.0, -5.0, -0.5)).with_degree(2)
    on_x = mesh.nodes_where(lambda x, y, z: abs(abs(x) - 5.0) < 1e-9)
    on_y = mesh.nodes_where(lambda x, y, z: abs(abs(y) - 5.0) < 1e-9)
    top = mesh.nodes_where(lambda x, y, z: abs(z - 0.5) < 1e-9)
    mesh = mesh.with_sets({"x_faces": on_x, "y_faces": on_y, "top": top})
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("navier_x", nodes="x_faces", y=0.0, z=0.0)
    setup.displacement("navier_y", nodes="y_faces", x=0.0, z=0.0)
    return mesh, setup


def _plate(level):
    mesh, setup = _navier_plate(level.params["n"], level.params["nz"])
    f = _modes(setup.build(), len(PLATE_EXACT) + 3)
    return {f"f{i + 1}": float(f[i]) for i in range(len(PLATE_EXACT))}


# ---------------------------------------------------------------------------------------------------- 21T
ZETA, F1 = 0.02, 45.897
PRESSURE_21T = 1e6


def _modal_history(K, M, f, zeta_mass, zeta_stiffness, t):
    """The exact response to a load f suddenly applied at t = 0, from rest, of M u'' + C u' + K u = f with
    C = a M + b K, by superposition of the modes (every one, scipy.linalg.eigh): [n_t, n_free]."""
    w2, phi = scipy.linalg.eigh(K, M)
    w = np.sqrt(w2)
    xi = zeta_mass / (2.0 * w) + zeta_stiffness * w / 2.0
    root = w * np.sqrt((xi ** 2 - 1.0).astype(complex))        # the roots -xi w +- root: real when overdamped
    plus, minus = -xi * w + root, -xi * w - root
    t = np.asarray(t)[:, None]
    decay = (minus * np.exp(plus * t) - plus * np.exp(minus * t)) / (minus - plus)    # 1 at t = 0, complex-safe
    return ((phi.T @ f) / w2 * (1.0 - decay)).real @ phi.T


def _21t(level):
    p = level.params
    mesh, setup = _navier_plate(p["n"], p["nz"])
    w1 = 2.0 * np.pi * F1
    setup.damping(mass=ZETA * w1, stiffness=ZETA / w1)
    setup.pressure("load", facets="top", p=PRESSURE_21T)
    structure = setup.build()
    centre = _unique(mesh, "centre", lambda x, y, z: (abs(x) < 1e-9) & (abs(y) < 1e-9) & (abs(z) < 1e-9))
    static = dj.analysis.static_analysis(structure)
    dt = 1.0 / (F1 * p["steps_per_period"])
    t = np.arange(0.0, 0.03 + 0.5 * dt, dt)
    result = dj.analysis.transient_analysis(structure, None, {"time": t},
                                            settings=dj.analysis.transient_settings(rho_inf=1.0))
    uz = np.asarray(result.displacement[:, centre, 2])
    k = int(np.argmin(uz))
    if not 0 < k < len(uz) - 1:
        raise ValueError(f"21T: the peak of the centre is at the end of the window (sample {k} of {len(uz)})")
    y0, y1, y2 = uz[k - 1], uz[k], uz[k + 1]
    shift = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)              # the vertex of the parabola through the three samples
    peak = y1 - 0.25 * (y0 - y2) * shift
    out = {"peak": 1e3 * abs(float(peak)), "peak_time": float(t[k] + shift * dt),
           "static": 1e3 * abs(float(static.displacement[centre, 2]))}
    if "history" in p:
        K, M = np.asarray(structure.stiffness().todense()), np.asarray(structure.mass().todense())
        exact = _modal_history(K, M, np.asarray(structure.load()), ZETA * w1, ZETA / w1, t)
        got = np.asarray(jax.vmap(structure.dofmap.restrict)(result.displacement))
        out["history"] = float(np.abs(got - exact).max() / np.abs(exact).max())
    return out


# ---------------------------------------------------------------------------------------------------- R0094
ROLLER = dict(R=50.0, E1=210000.0, E2=70000.0, nu=0.3, load=35000.0)


def _roller(level):
    """Hertz's contact of the roller; the contact by Lagrange multipliers runs on the CPU only (refused on the GPU):
    on a GPU the case runs under the default device of the host."""
    with jax.default_device(jax.devices("cpu")[0]):
        return _roller_on_the_cpu(level)


def _roller_on_the_cpu(level):
    R, load = ROLLER["R"], ROLLER["load"]
    e_star = 1.0 / ((1 - ROLLER["nu"] ** 2) / ROLLER["E1"] + (1 - ROLLER["nu"] ** 2) / ROLLER["E2"])
    b_hertz = float(np.sqrt(4.0 * load * R / (np.pi * e_star)))
    p0_hertz = float(2.0 * load / (np.pi * b_hertz))
    b_ref = 6.21
    h = b_ref / level.params["divisions"]
    mesh = combine({"DISC": disc(R, h, fine=1.5 * b_ref, cell_type="quad8"),
                    "BLOCK": block(4 * R, 4 * R, 1.4 * h, fine=1.5 * b_ref, top=-R, cell_type="quad8")})
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=ROLLER["E1"], nu=ROLLER["nu"])
    setup.assign("steel", cells="DISC")
    setup.material("aluminium", E=ROLLER["E2"], nu=ROLLER["nu"])
    setup.assign("aluminium", cells="BLOCK")
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("symmetry", nodes=["DISC.AXIS", "BLOCK.AXIS"], x=0.0)
    setup.displacement("base", nodes="BLOCK.BOTTOM", y=0.0)
    setup.displacement("press", nodes="DISC.TOP", y=0.0)
    setup.contact("touch", slave="DISC.ARC", master="BLOCK.TOP", method="lagrange")
    structure = setup.build()
    nodes = structure.contact_nodes
    x = jnp.asarray(mesh.nodes[nodes, 0])

    def solve(delta):
        result = dj.analysis.static_analysis(structure, {"press.y": -delta})
        force = result.contact.force[nodes, 1]
        total = jnp.sum(force)
        b = jnp.sqrt(4.0 * jnp.sum(force * x ** 2) / total)
        return 2.0 * total, b

    delta = 0.1                                                    # Newton on P(delta) = load, P' by jax.grad
    for _ in range(level.params["newton"]):
        P, dP = jax.value_and_grad(lambda d: solve(d)[0])(delta)
        delta = delta - (P - load) / dP
    P, b = solve(delta)
    return {"hertz_b": b_hertz, "hertz_p0": p0_hertz, "b": float(b), "p0": float(2.0 * P / (jnp.pi * b)),
            "load": float(P)}


# ---------------------------------------------------------------------------------------------------- the registry

_DATE = "2026-12-11"
#: the measured gaps of the verified quantities, (case, level) -> {quantity: gap} (relative; absolute for a zero
#: reference), CPU, written from the report (`python -m verification`) by whoever changes a level
_GAPS = {
    ('nafems-le1', '12x8'): {
        "sigma_yy_D": "-8.2e-04",
    },
    ('nafems-le10', '12x8x4'): {
        "sigma_yy_D": "+2.3e-02",
    },
    ('nafems-fv32', '16x8'): {
        "f1": "-3.6e-06", "f2": "+3.3e-05", "f3": "-1.1e-05", "f4": "+1.2e-05", "f5": "-4.6e-06", "f6": "-1.1e-05",
    },
    ('nafems-fv41', '4x40'): {
        "rigid": "+0.0e+00", "f1": "-1.4e-04", "f2": "-6.6e-05", "f3": "+2.6e-04", "f4": "+2.9e-04",
        "f5": "+1.1e-04",
    },
    ('nafems-fv52', '8x8x2'): {
        "rigid1": "+0.0e+00", "rigid2": "+0.0e+00", "rigid3": "+1.3e-05", "mode8": "+1.3e-04",
    },
    ('plate-3d-simply-supported', '8x8x2'): {
        "f1": "+5.5e-04", "f2": "+2.5e-03", "f3": "+2.5e-03", "f4": "+1.6e-05", "f5": "+1.6e-05", "f6": "+2.5e-03",
        "f7": "+7.3e-03", "f8": "+7.3e-03", "f9": "+3.5e-05", "f10": "+5.8e-03", "f11": "+5.8e-03",
        "f12": "+2.6e-04", "f13": "+2.6e-04",
    },
    ('nafems-21t', 'coarse'): {
        "history": "+1.7e-03",
    },
    ('nafems-le1', '48x32'): {
        "sigma_yy_D": "+4.1e-04",
    },
    ('nafems-le10', '36x24x8'): {
        "sigma_yy_D": "+5.4e-03",
    },
    ('nafems-fv52', '12x12x3'): {
        "rigid1": "+0.0e+00", "rigid2": "+0.0e+00", "rigid3": "+0.0e+00", "mode8": "+3.0e-05",
    },
    ('plate-3d-simply-supported', '12x12x3'): {
        "f1": "+1.1e-04", "f2": "+5.1e-04", "f3": "+5.1e-04", "f4": "+3.3e-06", "f5": "+3.3e-06", "f6": "+5.0e-04",
        "f7": "+1.5e-03", "f8": "+1.5e-03", "f9": "+7.0e-06", "f10": "+1.2e-03", "f11": "+1.2e-03",
        "f12": "+5.1e-05", "f13": "+5.1e-05",
    },
    ('nafems-21t', '8x8x2'): {
        "peak": "+9.5e-03", "peak_time": "-1.7e-02", "static": "-6.6e-03", "history": "+1.9e-03",
    },
    ('nafems-r0094-roller', 'h=b/10'): {
        "b": "-2.1e-03", "p0": "+2.9e-03", "load": "+3.1e-13", "hertz_b": "+7.5e-04", "hertz_p0": "+1.0e-04",
    },
    ('nafems-le10', '48x32x8'): {
        "sigma_yy_D": "+3.3e-03",
    },
}


def _level(case: str, name: str, tier: str, params: dict, tolerance: dict) -> Level:
    """A `Level` whose measured gaps are those of `_GAPS` for the quantities that have a tolerance."""
    gaps = _GAPS.get((case, name), {})
    # a verified quantity without its gap is a KeyError here: measure it first
    return Level(name, tier, params, tolerance, {q: f"{gaps[q]}, {_DATE}" for q in tolerance})


_LE1_NOTE = ("the node value of a stress is the mean of the values extrapolated from the cells around the node "
             "(`Structure.stress_state`)")
_FV52_NOTE = ("the bending modes 4-7 and 9-10 are reported, not verified: with u_z = 0 on the four bottom edges only, "
              "the 3D model converges to 43.4 Hz for the first bending mode, 5.4 % under the published 45.897 Hz, "
              "which assumes a plate-theory support (kinematics of the mid-plane); the Navier supports of the case "
              "plate-3d-simply-supported realize it (45.976 Hz against 45.971 Hz exact). The in-plane mode 8 does not "
              "depend on the support and is verified")
_PLATE_NOTE = "exact in 3D elasticity (Rayleigh-Lamb); NAFEMS FV52 gives 45.897 Hz for the first mode, -0.16 % of it"


def _modal_references(values, source, unit="Hz", note="") -> dict:
    return {f"f{i + 1}": Reference(v, unit, source, note) for i, v in enumerate(values)}


def _tol(quantities, value) -> dict:
    return {q: value for q in quantities}


_F32 = [f"f{i + 1}" for i in range(len(FV32_REF))]
_F41 = [f"f{i + 1}" for i in range(len(FV41_REF))]
_FP = [f"f{i + 1}" for i in range(len(PLATE_EXACT))]
_FV52_REF = {f"rigid{i + 1}": Reference(0.0, "Hz", "NAFEMS-R0015", "rigid-body mode, absolute gap") for i in range(3)}
_FV52_REF |= {f"mode{i}": Reference(FV52_FLEXURE.get(i, 193.59), "Hz", "NAFEMS-R0015",
                                    "in-plane mode" if i == 8 else _FV52_NOTE) for i in range(4, 11)}
_RIGID = ("rigid1", "rigid2", "rigid3")

CASES = [
    Case("nafems-le1", "LE1 elliptic membrane, plane stress", "static",
         {"sigma_yy_D": Reference(92.7, "MPa", "NAFEMS-TNSB", _LE1_NOTE)},
         (_level("nafems-le1", "12x8", "fast", dict(n_angle=12, n_radial=8, cell="quad8"), {"sigma_yy_D": 0.002}),
          _level("nafems-le1", "48x32", "slow", dict(n_angle=48, n_radial=32, cell="quad8"), {"sigma_yy_D": 0.001}),
          _level("nafems-le1", "12x8-quad4", "report", dict(n_angle=12, n_radial=8, cell="quad4"), {}),
          _level("nafems-le1", "12x8-tri6", "report", dict(n_angle=12, n_radial=8, cell="tri6"), {})),
         _le1),
    Case("nafems-le10", "LE10 thick elliptic plate, 3D", "static",
         {"sigma_yy_D": Reference(-5.38, "MPa", "NAFEMS-TNSB", "converges slowly with the cells across the thickness")},
         (_level("nafems-le10", "12x8x4", "fast", dict(n_angle=12, n_radial=8, n_thick=4), {"sigma_yy_D": 0.03}),
          _level("nafems-le10", "36x24x8", "slow", dict(n_angle=36, n_radial=24, n_thick=8), {"sigma_yy_D": 0.01}),
          _level("nafems-le10", "48x32x8", "report", dict(n_angle=48, n_radial=32, n_thick=8), {"sigma_yy_D": 0.005})),
         _le10),
    Case("nafems-fv32", "FV32 cantilevered tapered membrane, natural frequencies", "modal",
         _modal_references(FV32_REF, "NAFEMS-R0015"),
         (_level("nafems-fv32", "16x8", "fast", dict(nx=16, ny=8), _tol(_F32, 2e-4)),
          _level("nafems-fv32", "32x16", "report", dict(nx=32, ny=16), {})),
         _fv32),
    Case("nafems-fv41", "FV41 free thin cylinder (axisymmetric), natural frequencies", "modal",
         {"rigid": Reference(0.0, "Hz", "NAFEMS-R0015", "axial rigid-body mode, absolute gap")}
         | _modal_references(FV41_REF, "NAFEMS-R0015"),
         (_level("nafems-fv41", "4x40", "fast", dict(nr=4, nz=40), _tol(_F41, 0.001) | {"rigid": 0.01}),),
         _fv41),
    Case("nafems-fv52", "FV52 free square plate on its bottom edges, natural frequencies", "modal",
         _FV52_REF,
         (_level("nafems-fv52", "8x8x2", "fast", dict(n=8, nz=2), _tol(_RIGID, 0.01) | {"mode8": 5e-4}),
          _level("nafems-fv52", "12x12x3", "slow", dict(n=12, nz=3), _tol(_RIGID, 0.01) | {"mode8": 2e-4})),
         _fv52),
    Case("plate-3d-simply-supported", "thick plate, supports of Navier, 3D elasticity against Rayleigh-Lamb", "modal",
         {f"f{i + 1}": Reference(float(v), "Hz", "Srinivas-1970", _PLATE_NOTE) for i, v in enumerate(PLATE_EXACT)},
         (_level("plate-3d-simply-supported", "8x8x2", "fast", dict(n=8, nz=2), _tol(_FP, 0.01)),
          _level("plate-3d-simply-supported", "12x12x3", "slow", dict(n=12, nz=3), _tol(_FP, 0.002))),
         _plate),
    Case("nafems-21t", "21T suddenly loaded damped plate, transient", "transient",
         {"peak": Reference(4.524, "mm", "NAFEMS-R0016", "the peak of the centre, parabola through three samples"),
          "peak_time": Reference(0.0108, "s", "NAFEMS-R0016", "sampled instant, refined by a parabola"),
          "static": Reference(2.333, "mm", "NAFEMS-R0016"),
          "history": Reference(0.0, "-", "modal-superposition",
                               "largest gap of the displacements of the free dofs to the exact modal superposition "
                               "of the same semi-discrete model, over their largest value (absolute)")},
         (_level("nafems-21t", "coarse", "fast", dict(n=4, nz=2, steps_per_period=100, history=True),
                 {"history": 0.005}),
          _level("nafems-21t", "8x8x2", "slow", dict(n=8, nz=2, steps_per_period=100, history=True),
                 {"peak": 0.02, "peak_time": 0.03, "static": 0.015, "history": 0.005})),
         _21t),
    Case("nafems-r0094-roller", "R0094 benchmark 1, Hertz contact of an elastic roller on an elastic block", "contact",
         {"b": Reference(6.21, "mm", "NAFEMS-R0094", "the foundation (4R x 4R on the half model) is our choice: Hertz "
                         "assumes a half-space"),
          "p0": Reference(3585.0, "MPa", "NAFEMS-R0094", "Hertz"),
          "load": Reference(35000.0, "N/mm", "NAFEMS-R0094", "the load of the benchmark, reached by Newton on delta"),
          "hertz_b": Reference(6.21, "mm", "Johnson-1985", "closed form from the data R, E, nu, load"),
          "hertz_p0": Reference(3585.0, "MPa", "Johnson-1985", "closed form from the data R, E, nu, load")},
         (_level("nafems-r0094-roller", "h=b/10", "slow", dict(divisions=10, newton=3),
                 {"b": 0.01, "p0": 0.01, "load": 1e-9, "hertz_b": 0.001, "hertz_p0": 0.001}),),
         _roller, device="cpu"),
]
