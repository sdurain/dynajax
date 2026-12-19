"""The damping by region of dyna_jax against the dof-wise damping of the thesis on the pin-disc (step A of the plan
docs/plans/2026-11-27-pin-disc.md, decision docs/decisions/2026-11-27-pin-disc.md): the damping rates of the 50 free
modes of the thesis and its CEA of case 48, with each C.

    OPENBLAS_NUM_THREADS=8 python bench/bench_damping_regions.py [--thesis DIR] [--deck PATH]

The two C, alpha = 350 1/s on the pad, 13 on the disc and the mass, 38 on the blade, beta = 1e-6 s everywhere:
  per cell (dyna_jax)   C = sum over the cells of alpha_c M_c + beta K: the ``damping_mass`` of the materials of the
                        four parts of the tree of the deck (`Setup.material`, since MD8), its C assembled by
                        `Structure._damping` (its mass part: beta = 0 there, and beta K added with the K of ANSYS, the
                        same in both since beta is uniform);
  dof-wise (the thesis) C = 1/2 (A M + M A) + 1/2 (B K + K B), A and B diagonal, a dof taking the alpha and beta of the
                        first of its components (pad, mass, disc, blade): `build_component_damping` of the thesis.
K and M are those of ANSYS (the matrices of the thesis, `<thesis>/data/macro/full`); the mass of dyna_jax equals them
to 1.8e-13 (checked again here). The damping rate of a mode is sigma = phi^T C phi / 2 (M-normalized phi: the decay
rate of its envelope, 1/s) and its ratio sigma / omega; the complex eigenvalues of the 50 modes coupled by C (state
space) are compared too. The CEA of case 48 is that of the thesis (`pindisc/macro/cea.py`: the active pairs of its
static bonded in the normal direction, the friction linearized, 200 constrained real modes), its functions run once
for the real modes, then with each C.

``--thesis`` is the folder that holds the package `pindisc` of the thesis and its `data` (default: the copy of step
0, ~/prototypes/pindisc_transient/reference, with its `case48_reference.npz`), read only; the deck
is `pin_disc/frein.cdb` of HYTWIN_USECASES (the `model.cdb` of the thesis, byte for byte). About 45 min and 20 GB (the
50 free modes, then the 200 constrained modes of the CEA, by SuperLU). Results: bench/results/damping_regions.json.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")                    # a CPU benchmark: the GPU is installed too
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # never take 75 % of the shared GPU

import argparse
import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the dyna_jax of this checkout, not the installed one
import dyna_jax as dj  # noqa: E402

OUT = Path(__file__).parent / "results" / "damping_regions.json"
#: alpha (1/s) of each part of the deck's tree (its last name) and of the component of the thesis; beta (s).
ALPHA = {"PATIN": 350.0, "MASS": 13.0, "DISC": 13.0, "LAME": 38.0}
COMPONENT = {"PATIN": "pion", "MASS": "mass", "DISC": "disc", "LAME": "lame"}
BETA = 1e-6
#: The materials of the four bodies (decision 2026-11-27-pin-disc.md): only rho counts here (the mass part of C; the
#: pad isotropic, its moduli unused).
MATERIALS = {"DISC": (130e9, 0.21, 7110.0), "LAME": (77e9, 0.32, 2760.0), "MASS": (210e9, 0.3, 7850.0),
             "PATIN": (2.0e9, 0.15, 2400.0)}


def stamp(t0, text):
    print(f"[{time.perf_counter() - t0:7.0f} s] {text}", flush=True)


def per_cell_mass_part(deck_path):
    """sum over the cells of alpha_c M_c on every dof (scipy, the dof 3 node + c of ANSYS), the consistent mass of
    dyna_jax, the cells of each body by part (the parts of the tree of the deck)."""
    deck = dj.exchange.read_deck(deck_path, units="m")
    mesh, tree = dj.model.Mesh.from_deck(deck), dj.model.ProductTree.from_deck(deck)
    setup = dj.model.Setup(mesh, tree)
    paths = {path.rsplit("/", 1)[-1]: path for path in tree.paths("part")}
    for body, (E, nu, rho) in MATERIALS.items():
        setup.material(body.lower(), E=E, nu=nu, rho=rho, damping_mass=ALPHA[body])
        setup.assign(body.lower(), cells=paths[body])
    structure = setup.build()
    params = structure._params(None, "bench")
    order = np.asarray(structure.dofmap.restrict(jnp.arange(structure.dofmap.n_dofs).reshape(mesh.n_nodes, 3)))
    assert np.array_equal(order, np.arange(order.size)), "no prescribed dof: the free dofs are every dof, in order"
    C = structure._damping(params).to_scipy().tocsr()
    M = structure.mass().to_scipy().tocsr()
    cells = {body: tree.cells(path, mesh) for body, path in paths.items()}
    return C, M, mesh, cells


def rates(C, modes):
    """sigma_i = phi_i^T C phi_i / 2 of the M-normalized modes [n, m]."""
    return 0.5 * np.einsum("ij,ij->j", modes, C @ modes)


def coupled(C, modes, omega):
    """The complex eigenvalues of q'' + Phi^T C Phi q' + Omega^2 q = 0 (state space), paired with the modes by their
    imaginary part (the closest, positive), as -Re (the decay rate) and Im / (2 pi)."""
    n = omega.size
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-np.diag(omega**2), -(modes.T @ (C @ modes))]])
    w = np.linalg.eigvals(A)
    w = w[np.imag(w) > 0]
    w = w[np.argsort(np.imag(w))]
    return -np.real(w), np.imag(w) / (2 * np.pi)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--thesis", default=str(Path.home() / "prototypes/pindisc_transient/"
                                                                "reference"))
    parser.add_argument("--deck", default=str(Path(os.environ.get("HYTWIN_USECASES", "")) / "pin_disc" / "frein.cdb"))
    args = parser.parse_args()
    t0 = time.perf_counter()
    sys.path.insert(0, args.thesis)
    from pindisc.common.constraints import build_constraint_basis
    from pindisc.common.fem import build_component_damping
    from pindisc.common.modal import complex_modes, constrained_modes, project_with_friction
    from pindisc.macro import config
    from pindisc.macro.model import damping as thesis_damping, free_dofs, load_contact_operators, load_full_model, \
        load_model_info
    from pindisc.macro.rom import free_modes

    full, info = load_full_model(), load_model_info()
    K, M = full["K"].tocsr(), full["M"].tocsr()
    ndof = K.shape[0]
    reference = np.load(Path(args.thesis) / "case48_reference.npz")
    stamp(t0, f"the matrices of the thesis, {ndof} dofs")

    # the two C
    C_alpha, M_dj, mesh, cells = per_cell_mass_part(args.deck)
    mass_gap = float(scipy.sparse.linalg.norm(M_dj - M) / scipy.sparse.linalg.norm(M))
    stamp(t0, f"dyna_jax: {mesh.n_cells} cells, its mass against ANSYS {mass_gap:.1e}")
    C_cell = (C_alpha + BETA * K).tocsr()
    C_dof = thesis_damping(M, K, info, "temporal").tocsr()
    C_cea = thesis_damping(M, K, info, "cea").tocsr()
    every = np.zeros(info["n_nodes"].item(), dtype=int)
    for name in ("pion", "mass", "disc", "lame"):
        every[info[name]] += 1
    assert every.min() >= 1, "every node in a component: the defaults of the thesis never count"
    same_cea = float(scipy.sparse.linalg.norm(C_cea - C_dof))
    components = {k: v for k, v in config.COMPONENT_DAMPING.items()}
    assert all(v["beta"] == BETA for v in components.values())
    assert {COMPONENT[b]: a for b, a in ALPHA.items()} == {k: v["alpha"] for k, v in components.items()}
    ours = build_component_damping(M, 0.0 * K, info, components)               # the mass part dof-wise
    whole = float(scipy.sparse.linalg.norm(C_cell - C_dof) / scipy.sparse.linalg.norm(C_dof))
    difference = (C_alpha - ours).tocsr()                    # the mass parts: beta K is the same in both
    noise = float(scipy.sparse.linalg.norm(difference[(3 * np.unique(mesh.nodes_of(cells["DISC"]))[:, None]
                                                       + np.arange(3)).ravel()]) / scipy.sparse.linalg.norm(ours))
    difference.data[np.abs(difference.data) < 1e-9 * np.abs(ours.data).max()] = 0.0   # the round-off of the masses
    difference.eliminate_zeros()
    rows = np.unique(difference.nonzero()[0])
    nodes = np.unique(rows // 3)
    body_of = {b: np.unique(mesh.nodes_of(c)) for b, c in cells.items()}
    where = {b: int(np.isin(nodes, n).sum()) for b, n in body_of.items()}
    relative = float(scipy.sparse.linalg.norm(difference) / scipy.sparse.linalg.norm(ours))
    stamp(t0, f"C per cell against dof-wise: the mass parts {relative:.3e} (Frobenius; on the disc rows {noise:.1e}), "
              f"the whole C {whole:.3e}; {rows.size} rows of {nodes.size} nodes differ, by body {where}; the C of the "
              f"CEA = the temporal one ({same_cea:g})")

    # the generalized eigenvalues of the mass parts on the nodes of the cells that differ (the blade cells at an
    # interface): those of the cells lie in [min alpha, max alpha]; the dof-wise one may go below
    shared = np.intersect1d(body_of["LAME"], np.union1d(body_of["PATIN"], body_of["MASS"]))
    blade = cells["LAME"]
    conn = mesh.cells["hex8"][blade]                                          # one cell type: hex8
    touching = blade[np.isin(conn, shared).any(axis=1)]
    layer = np.unique(mesh.nodes_of(touching))
    dofs = (3 * layer[:, None] + np.arange(3)).ravel()
    sub = lambda A: A[dofs][:, dofs].toarray()
    lowest = {name: float(scipy.linalg.eigh(sub(A), sub(M), eigvals_only=True, subset_by_index=[0, 0])[0])
              for name, A in (("per_cell", C_alpha), ("dof_wise", ours))}
    stamp(t0, f"{touching.size} blade cells at an interface ({shared.size} nodes), {dofs.size} dofs: the lowest "
              f"eigenvalue of (C_alpha, M) there {lowest}")

    # the 50 free modes of the thesis
    free = free_dofs(info, ndof)
    T = sp.csr_matrix((np.ones(free.size), (free, np.arange(free.size))), shape=(ndof, free.size))
    hz, modes = free_modes(K, M, T, 50)
    omega = 2 * np.pi * hz
    frequency_gap = float(np.abs(hz / reference["free_modes_hz"] - 1).max())
    stamp(t0, f"the 50 free modes, {hz[0]:.2f} to {hz[-1]:.2f} Hz (against the thesis {frequency_gap:.1e})")
    disc_dofs = (3 * body_of["DISC"][:, None] + np.arange(3)).ravel()
    on_disc = np.einsum("ij,ij->j", modes[disc_dofs], (M @ modes)[disc_dofs])      # the share of the kinetic energy
    sigma = {name: rates(C, modes) for name, C in (("per_cell", C_cell), ("dof_wise", C_dof))}
    shift = sigma["per_cell"] / sigma["dof_wise"] - 1.0
    decay = {name: coupled(C, modes, omega) for name, C in (("per_cell", C_cell), ("dof_wise", C_dof))}
    coupled_shift = decay["per_cell"][0] / decay["dof_wise"][0] - 1.0
    disc = on_disc > 0.5
    stamp(t0, f"the damping rates: per cell / dof-wise - 1 on the {disc.sum()} disc modes at most "
              f"{np.abs(shift[disc]).max():.1e}, on the {(~disc).sum()} others {shift[~disc].min():+.3f} to "
              f"{shift[~disc].max():+.3f}; coupled {coupled_shift.min():+.3f} to {coupled_shift.max():+.3f}")

    # the CEA of case 48, once per C
    pn, pt, _ = load_contact_operators()
    active, mu = reference["static_active_idx"], float(reference["mu"])
    pn_a, pt_a = pn[active], pt[active]
    T = build_constraint_basis(ndof, free, pn_a)
    real_hz, V = constrained_modes(K, M, T, config.N_MODES_CEA)
    stamp(t0, f"the CEA: {active.size} active pairs, mu {mu}, {real_hz.size} real modes {real_hz[0]:.0f} to "
              f"{real_hz[-1]:.0f} Hz")
    s = config.FRICTION_SIGN
    Mr, Kr = (project_with_friction(A, V, pn_a, pt_a, mu, s) for A in (M, K))
    cea = {}
    for name, C in (("dof_wise", C_cea), ("per_cell", C_cell)):
        w, _ = complex_modes(Mr, project_with_friction(C, V, pn_a, pt_a, mu, s), Kr)
        f = np.imag(w) / (2 * np.pi)
        keep = np.flatnonzero((f > config.F_MIN_CEA) & (f <= config.F_MAX_CEA))
        keep = keep[np.argsort(f[keep])]
        cea[name] = {"freq_hz": f[keep], "re": np.real(w[keep])}
        unstable = np.real(w[keep]) > 0
        stamp(t0, f"the CEA with C {name}: {keep.size} modes, unstable "
                  + ", ".join(f"{a:.4f} Hz (Re {b:.4f} 1/s)" for a, b in zip(f[keep][unstable],
                                                                              np.real(w[keep])[unstable])))
    unstable = {name: (c["freq_hz"][c["re"] > 0], c["re"][c["re"] > 0]) for name, c in cea.items()}
    n = min(cea["dof_wise"]["re"].size, cea["per_cell"]["re"].size)
    shifts = cea["per_cell"]["re"][:n] - cea["dof_wise"]["re"][:n]

    result = {
        "matrices": {"ndof": int(ndof), "mass_dyna_jax_against_ansys": mass_gap,
                     "mass_part_relative_difference": relative, "mass_part_difference_on_the_disc_rows": noise,
                     "C_relative_difference": whole, "rows_that_differ": int(rows.size),
                     "nodes_that_differ_by_body": where, "C_cea_minus_C_temporal": same_cea},
        "interface_layer": {"blade_cells": int(touching.size), "shared_nodes": int(shared.size),
                            "dofs": int(dofs.size), "lowest_eigenvalue_of_C_alpha_over_M": lowest},
        "free_modes": {"hz": hz.tolist(), "against_thesis": frequency_gap, "disc_share": on_disc.tolist(),
                       "sigma_per_cell": sigma["per_cell"].tolist(), "sigma_dof_wise": sigma["dof_wise"].tolist(),
                       "ratio_per_cell": (sigma["per_cell"] / omega).tolist(),
                       "ratio_dof_wise": (sigma["dof_wise"] / omega).tolist(), "relative_shift": shift.tolist(),
                       "coupled_decay_per_cell": decay["per_cell"][0].tolist(),
                       "coupled_decay_dof_wise": decay["dof_wise"][0].tolist(),
                       "coupled_relative_shift": coupled_shift.tolist()},
        "cea_case48": {"active_pairs": int(active.size), "mu": mu, "real_modes_hz": [float(real_hz[0]),
                                                                                     float(real_hz[-1])],
                       "reference_unstable": [float(reference["cea_unstable_freq_hz"][0]),
                                              float(reference["cea_unstable_re"][0])],
                       **{f"unstable_{name}": [[float(a), float(b)] for a, b in zip(*unstable[name])]
                          for name in cea},
                       "modes": n, "re_shift_max": float(np.abs(shifts).max()),
                       "freq_hz": cea["dof_wise"]["freq_hz"][:n].tolist(),
                       "re_dof_wise": cea["dof_wise"]["re"][:n].tolist(),
                       "re_per_cell": cea["per_cell"]["re"][:n].tolist()},
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    stamp(t0, f"written {OUT}")


if __name__ == "__main__":
    main()
