"""The CEA of case 48 of the pin-disc of the thesis against the number of real modes of its projection (task T02.5,
decision docs/decisions/2026-12-03-complex-eigenvalue-analysis.md).

    OPENBLAS_NUM_THREADS=8 taskset -c 1-79:2 python bench/bench_cea_pindisc.py [--thesis DIR] [--deck PATH]
        [--modes 100 200 400 800] [--no-untruncated]

The thesis writes the motion about its static as T^T (I + mu H / 2) (M u'' + C u' + K u) = 0, with T a basis of the
dofs that keep its active pairs closed (`build_constraint_basis`, the rows pn of the active pairs) and H = pt_a^T pn_a,
and projects it on 200 real modes of the constrained system (`pindisc/macro/cea.py`, `config.N_MODES_CEA`); dyna_jax
(`linearize`, then `modal_analysis(..., C=, settings=modal_settings(symmetric=False))`) solves the same equation on
every dof (the proof of the equivalence is in the decision). This bench runs, with the functions of the thesis, the
K and M of ANSYS and the C per cell of `bench_damping_regions.py` (alpha by body, beta K):

- the projection on the N lowest real modes, N in ``--modes`` (one shift-invert Lanczos of the thesis for the largest
  N, then its first N modes for each N): the complex modes up to 3.3 kHz, the unstable one;
- the same equation without projection, on the whole T (336 917 unknowns): shift-invert Arnoldi of its state form
  at sigma = -1 kHz x 2 pi (P(sigma) = K + sigma C + sigma^2 M by SuperLU, ARPACK), written here with SciPy alone,
  independent of dyna_jax (``--no-untruncated`` skips it: 21 min and 20 GB).

The first tests the bench: N = 200 must give the CEA of the thesis with the C per cell (2937.5794 Hz, Re 132.5141 1/s,
`bench_damping_regions.py`). The second is the limit of the first as N grows, and the value that
tests/test_cea.py::test_case_48_of_the_pin_disc checks dyna_jax against.

``--thesis`` is the folder holding the package `pindisc` of the thesis, its `data` and `case48_reference.npz` (default
``HYTWIN_PINDISC_REFERENCE``, else ~/prototypes/pindisc_transient/reference), read only (no
bytecode written there); ``--deck`` the deck of the pin-disc (default ``HYTWIN_PINDISC``/ansys/model.cdb). Results:
bench/results/cea_pindisc.json.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")                    # a CPU benchmark: the GPU is installed too
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # never take 75 % of the shared GPU

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

sys.dont_write_bytecode = True                                    # the folder of the thesis is read only
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the dyna_jax of this checkout, not the installed one
from bench_damping_regions import BETA, per_cell_mass_part  # noqa: E402

OUT = Path(__file__).parent / "results" / "cea_pindisc.json"
#: The band of the modes compared (Hz), the shift of the untruncated Arnoldi (1/s) and its number of eigenvalues (in
#: conjugate pairs: 14 modes of positive frequency, 770 Hz to 3.7 kHz).
BAND, SHIFT, EIGENVALUES = (0.1, 3300.0), -2.0 * np.pi * 1000.0, 28


def stamp(t0, text):
    print(f"[{time.perf_counter() - t0:7.0f} s] {text}", flush=True)


def in_band(w):
    """The eigenvalues ``w`` of positive frequency in `BAND`, by frequency."""
    f = np.imag(w) / (2 * np.pi)
    w = w[(f > BAND[0]) & (f <= BAND[1])]
    return w[np.argsort(np.imag(w))]


def pairs(w):
    """``[[f (Hz), Re (1/s)], ...]`` of the eigenvalues ``w``."""
    return [[float(np.imag(z) / (2 * np.pi)), float(np.real(z))] for z in w]


def untruncated(K, M, C, T, pn_a, pt_a, mu, sign, t0):
    """The complex modes of T^T (I + sign mu H / 2) (M u'' + C u' + K u) = 0 on the whole T: shift-invert Arnoldi of
    its state form [[0, I], [-M^-1 K, -M^-1 C]] at `SHIFT`; ``(eigenvalues in BAND, seconds, solves)``."""
    from pindisc.common.modal import project_with_friction

    start = time.perf_counter()
    Kp, Mp, Cp = (sp.csc_matrix(project_with_friction(A, T, pn_a, pt_a, mu, sign)) for A in (K, M, C))
    n = Kp.shape[0]
    lu = sla.splu((Kp + SHIFT * Cp + SHIFT**2 * Mp).tocsc(), permc_spec="COLAMD")
    stamp(t0, f"untruncated: {n} unknowns, P(sigma) factorized by SuperLU")
    shifted = (Cp + SHIFT * Mp).tocsr()
    solves = [0]

    def inverse(z):                                    # (A - sigma I)^-1 z of the state form, by P(sigma)
        x, y = z[:n], z[n:]
        w = -lu.solve(Mp @ y + shifted @ x)
        solves[0] += 1
        return np.concatenate([w, x + SHIFT * w])

    theta = sla.eigs(sla.LinearOperator((2 * n, 2 * n), matvec=inverse, dtype=float), k=EIGENVALUES, which="LM",
                     tol=1e-12, v0=np.ones(2 * n), return_eigenvectors=False)
    return in_band(SHIFT + 1.0 / theta), time.perf_counter() - start, solves[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    default = os.environ.get("HYTWIN_PINDISC_REFERENCE",
                             str(Path.home() / "prototypes/pindisc_transient/reference"))
    parser.add_argument("--thesis", default=default)
    parser.add_argument("--deck", default=str(Path(os.environ.get("HYTWIN_PINDISC", "")) / "ansys" / "model.cdb"))
    parser.add_argument("--modes", type=int, nargs="+", default=[100, 200, 400, 800])
    parser.add_argument("--no-untruncated", action="store_true")
    args = parser.parse_args()
    t0 = time.perf_counter()
    sys.path.insert(0, args.thesis)
    from pindisc.common.constraints import build_constraint_basis
    from pindisc.common.modal import complex_modes, constrained_modes, project_with_friction
    from pindisc.macro import config
    from pindisc.macro.model import free_dofs, load_contact_operators, load_full_model, load_model_info

    full, info = load_full_model(), load_model_info()
    K, M = full["K"].tocsr(), full["M"].tocsr()
    ndof = K.shape[0]
    C_alpha, _, _, _ = per_cell_mass_part(args.deck)
    C = (C_alpha + BETA * K).tocsr()
    reference = np.load(Path(args.thesis) / "case48_reference.npz")
    active, mu, sign = reference["static_active_idx"], float(reference["mu"]), config.FRICTION_SIGN
    pn, pt, _ = load_contact_operators()
    pn_a, pt_a = pn[active], pt[active]
    T = build_constraint_basis(ndof, free_dofs(info, ndof), pn_a).tocsc()
    stamp(t0, f"the matrices of ANSYS ({ndof} dofs), the C per cell; {active.size} active pairs, mu {mu}; T "
              f"{T.shape[0]} x {T.shape[1]}")

    result = {"ndof": int(ndof), "unknowns": int(T.shape[1]), "active_pairs": int(active.size), "mu": mu,
              "band_hz": list(BAND), "thesis_per_cell": [2937.5794, 132.5141], "truncated": {}}
    largest = max(args.modes)
    start = time.perf_counter()
    real_hz, V = constrained_modes(K, M, T, largest)
    lanczos = time.perf_counter() - start
    stamp(t0, f"{largest} real modes, {real_hz[0]:.1f} to {real_hz[-1]:.1f} Hz, in {lanczos:.0f} s")
    Mr, Kr, Cr = (project_with_friction(A, V, pn_a, pt_a, mu, sign) for A in (M, K, C))
    for n in sorted(args.modes):
        w, _ = complex_modes(Mr[:n, :n], Cr[:n, :n], Kr[:n, :n])
        w = in_band(w)
        grows = w[np.real(w) > 0]
        result["truncated"][str(n)] = {"highest_real_mode_hz": float(real_hz[n - 1]), "modes": pairs(w),
                                       "unstable": pairs(grows)}
        stamp(t0, f"N = {n} (to {real_hz[n - 1]:.0f} Hz): {w.size} modes in the band, unstable "
                  + ", ".join(f"{f:.4f} Hz (Re {r:.4f} 1/s)" for f, r in pairs(grows)))
    result["lanczos_s"] = round(lanczos, 1)

    if not args.no_untruncated:
        w, seconds, solves = untruncated(K, M, C, T, pn_a, pt_a, mu, sign, t0)
        grows = w[np.real(w) > 0]
        result["untruncated"] = {"modes": pairs(w), "unstable": pairs(grows), "seconds": round(seconds, 1),
                                 "solves": solves, "shift": SHIFT}
        stamp(t0, f"untruncated: {w.size} modes in the band, unstable "
                  + ", ".join(f"{f:.4f} Hz (Re {r:.4f} 1/s)" for f, r in pairs(grows)) + f"; {seconds:.0f} s, "
                  f"{solves} solves")
        whole = pairs(grows)[0] if grows.size else (np.nan, np.nan)      # none unstable in the band: NaN
        for n, one in result["truncated"].items():
            f, r = one["unstable"][0] if one["unstable"] else (np.nan, np.nan)
            stamp(t0, f"N = {n}: the unstable mode against the untruncated one: f {f / whole[0] - 1:+.2e}, "
                      f"Re {r / whole[1] - 1:+.2e}")
    result["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    stamp(t0, f"written {OUT}")


if __name__ == "__main__":
    main()
