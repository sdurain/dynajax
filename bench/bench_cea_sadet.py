"""The complex eigenvalue analysis of the brake of Sadet et al. (MSSP 153, 2021, section 4) by the homotopy
perturbation (task T02.11, decision docs/decisions/2026-12-16-homotopy-cea.md): the bases of the paper
against Arnoldi on the whole model, and their times.

    OPENBLAS_NUM_THREADS=8 flock ~/.cache/dyna_jax/perf.lock taskset -c 1-79:2 python bench/bench_cea_sadet.py
        [--orders 0 1 2 3 4 5 6] [--multiples 1 2 3 4 5 6 7]

The model is ``tests/test_homotopy.py::sadet_brake`` (51 384 unknowns once linearized), its tangent with and
without its friction (the nominal problem). m is the number of real modes of the nominal problem below 20 kHz (the
complex modes of interest of the paper), and the bands 22 and 24 kHz give the real modes of its section 4.5. First,
from scratch: the real modes of the nominal (the bands), Arnoldi on the m lowest complex modes (the reference) and
the homotopy at its defaults (2 m real modes, order 3). Then the bases of the paper: m, 2 m and the real modes of
the bands 22 and 24 kHz, each with the orders ``--orders`` (sections 4.3 and 4.5), and the real modes alone,
``--multiples`` times m (order 0; section 4.3); the real modes of each number are computed once (by its first
analysis) and kept for the others, so that the time of each analysis is that of the homotopy alone and the time of
the real modes is said once. Each analysis: its eigenvalues, their largest relative gap to Arnoldi (each to the
closest one), that of their real parts, the largest backward error of its modes on the whole problem and the least
MAC to Arnoldi. Results: bench/results/cea_sadet.json.
"""
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "meshes")]   # this checkout, the model of the tests
import jax  # noqa: E402

import dyna_jax as dj  # noqa: E402
from dyna_jax.linalg import _homotopy  # noqa: E402
from test_homotopy import sadet_brake  # noqa: E402

OUT = ROOT / "bench" / "results" / "cea_sadet.json"
BANDS = (20e3, 22e3, 24e3)


def stamp(t0, text):
    print(f"[{time.perf_counter() - t0:7.0f} s] {text}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--orders", type=int, nargs="+", default=list(range(7)))
    parser.add_argument("--multiples", type=int, nargs="+", default=list(range(1, 8)))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    jax.config.update("jax_enable_x64", True)
    t0 = time.perf_counter()
    structure, static = sadet_brake()
    system = dj.analysis.linearize(structure, static)
    bonded = dj.analysis.linearize(structure, static, friction=False)
    nominal = (bonded.stiffness, bonded.mass)
    K, C, M = (A.to_scipy().tocsr() for A in (system.stiffness, system.damping, system.mass))
    norms = [spla.norm(A) for A in (K, C, M)]
    n = int(system.stiffness.n)
    stamp(t0, f"the brake at its sliding equilibrium, linearized with and without its friction: {n} unknowns")

    def timed(**kwargs):
        began = time.perf_counter()
        cea = dj.analysis.modal_analysis(**kwargs)
        return np.asarray(cea.eigenvalues), np.asarray(cea.modes), time.perf_counter() - began

    began = time.perf_counter()
    real = np.asarray(dj.analysis.modal_analysis(*nominal, 80).frequencies)
    bands = {f"{band / 1e3:.0f} kHz": int(np.sum(real < band)) for band in BANDS}
    m = bands["20 kHz"]
    result = {"unknowns": n, "bands": bands, "real_modes_80_s": round(time.perf_counter() - began, 1),
              "real_frequencies": real.tolist(), "runs": []}
    stamp(t0, f"80 real modes of the nominal in {result['real_modes_80_s']:.0f} s: below 20, 22, 24 kHz {bands}")
    want, exact, seconds = timed(K=system.stiffness, M=system.mass, n_modes=m, C=system.damping,
                                 settings=dj.analysis.modal_settings(symmetric=False))
    result["arnoldi"] = {"seconds": round(seconds, 1), "eigenvalues": [[z.real, z.imag] for z in want.tolist()]}
    stamp(t0, f"Arnoldi, {m} modes: {seconds:.0f} s; unstable {want[want.real > 0]}")

    def measured(lam, phi):
        close = np.abs(lam[:, None] - want[None, :]).argmin(axis=1)
        r = K @ phi + (C @ phi) * lam + (M @ phi) * lam ** 2
        eta = np.linalg.norm(r, axis=0) / ((norms[0] + np.abs(lam) * norms[1] + np.abs(lam) ** 2 * norms[2])
                                           * np.linalg.norm(phi, axis=0))
        b = exact[:, close]
        mac = np.abs(np.sum(phi.conj() * b, axis=0)) ** 2 / (np.sum(np.abs(phi) ** 2, axis=0)
                                                             * np.sum(np.abs(b) ** 2, axis=0))
        return {"gap": float(np.max(np.abs(lam - want[close]) / np.abs(want[close]))),
                "gap_re": float(np.max(np.abs(lam.real - want[close].real) / np.abs(want[close].real))),
                "eta": float(eta.max()), "mac": float(mac.min()), "unstable": int(np.sum(lam.real > 0)),
                "eigenvalues": [[z.real, z.imag] for z in lam.tolist()], "backward": eta.tolist()}

    lam, phi, seconds = timed(K=system.stiffness, M=system.mass, n_modes=m, C=system.damping, nominal=nominal,
                              settings=dj.analysis.modal_settings(method="homotopy", symmetric=False))
    result["defaults"] = {"seconds": round(seconds, 1), **measured(lam, phi)}
    stamp(t0, f"the homotopy at its defaults: {seconds:.0f} s; against Arnoldi {result['defaults']['gap']:.1e}, "
              f"Re {result['defaults']['gap_re']:.1e}")

    kept, eigsh = {}, _homotopy._eigsh

    def reuse(K0, M0, nm, options):
        if nm not in kept:
            began = time.perf_counter()
            kept[nm] = jax.block_until_ready(eigsh(K0, M0, nm, options))
            kept[f"{nm} s"] = time.perf_counter() - began
        return kept[nm]

    _homotopy._eigsh = reuse
    plans = [(nm, order) for nm in dict.fromkeys((m, 2 * m, bands["22 kHz"], bands["24 kHz"]))
             for order in args.orders]
    plans += [(k * m, 0) for k in args.multiples if (k * m, 0) not in plans]
    for nm, order in plans:
        fresh = nm not in kept
        settings = dj.analysis.modal_settings(method="homotopy", symmetric=False, homotopy_order=order,
                                              real_modes=nm)
        lam, phi, seconds = timed(K=system.stiffness, M=system.mass, n_modes=m, C=system.damping,
                                  nominal=nominal, settings=settings)
        run = {"real_modes": nm, "order": order,
               "seconds": round(seconds - (kept[f"{nm} s"] if fresh else 0.0), 1), **measured(lam, phi)}
        if fresh:
            run["real_modes_s"] = round(kept[f"{nm} s"], 1)
        result["runs"].append(run)
        stamp(t0, f"{nm} real modes, order {order}: against Arnoldi {run['gap']:.1e}, Re {run['gap_re']:.1e}, "
                  f"backward {run['eta']:.1e}, MAC {run['mac']:.6f}, unstable {run['unstable']}; {run['seconds']:.0f} s"
                  + (f" and the real modes {run['real_modes_s']:.0f} s" if fresh else ""))
    result["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    stamp(t0, f"written {OUT}")


if __name__ == "__main__":
    main()
