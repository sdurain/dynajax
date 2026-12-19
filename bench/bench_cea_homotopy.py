"""The complex eigenvalue analysis of case 48 of the pin-disc by the homotopy perturbation (task T02.11, decision
docs/decisions/2026-12-16-homotopy-cea.md): its unstable mode against the order and the number of real modes, and
its times, beside Arnoldi on the whole model.

    OPENBLAS_NUM_THREADS=8 flock ~/.cache/dyna_jax/perf.lock taskset -c 1-79:2 python bench/bench_cea_homotopy.py
        [--real-modes 24 50 200] [--orders 0 1 2 3 4] [--device gpu]

The model is that of ``tests/test_cea.py::pin_disc_48`` (``HYTWIN_PINDISC``, ``HYTWIN_PINDISC_REFERENCE``: the
deck of the thesis, the bonds of Lagrange, the active set of its static; 337 074 free dofs), linearized with and
without its friction (``linearize(..., friction=False)``, the nominal problem). For each number of real modes: one
analysis per order, 12 modes at the shift -1 kHz x 2 pi, against the eigenvalues of the thesis on its whole
constrained basis (``tests/test_cea.py::CASE_48``, unstable mode 2921.1791 Hz, Re 205.2279 1/s); the real modes of
the nominal problem are computed once per number (the first order) and kept for the others, so that the time of
each order is that of the homotopy alone and the time of the real modes is said once. The homotopy at its
defaults (order 3, twice 12 real modes) and Arnoldi on the whole model are timed in full first, from scratch
(``--no-whole`` skips them). ``--device gpu`` runs it on
the GPU (LOBPCG, cuDSS, the eig of the reduced problem; XLA_PYTHON_CLIENT_PREALLOCATE=false). Results:
bench/results/cea_homotopy.json.
"""
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # never take 75 % of the shared GPU
if "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] == "gpu":
    os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")           # the host callbacks run on the CPU
else:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "meshes")]   # this checkout, the model of test_cea.py
import jax  # noqa: E402

import dyna_jax as dj  # noqa: E402
from dyna_jax.linalg import _homotopy  # noqa: E402
from test_cea import CASE_48, pin_disc_48  # noqa: E402

OUT = ROOT / "bench" / "results" / "cea_homotopy.json"
#: The modes asked and the shift (rad/s) of tests/test_cea.py::test_case_48_of_the_pin_disc.
MODES, SHIFT = 12, -2.0 * np.pi * 1000.0


def stamp(t0, text):
    print(f"[{time.perf_counter() - t0:7.0f} s] {text}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--real-modes", type=int, nargs="+", default=[24, 50, 200])
    parser.add_argument("--orders", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    parser.add_argument("--no-whole", action="store_true", help="skip the defaults from scratch and Arnoldi")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    jax.config.update("jax_enable_x64", True)
    root, reference = (os.environ.get(name) for name in ("HYTWIN_PINDISC", "HYTWIN_PINDISC_REFERENCE"))
    if not root or not reference:
        sys.exit("set HYTWIN_PINDISC and HYTWIN_PINDISC_REFERENCE (~/.config/dyna_jax/env)")
    t0 = time.perf_counter()
    device = jax.devices(args.device if args.device == "cpu" else "gpu")[0]
    structure, start = pin_disc_48(Path(root), Path(reference))
    with jax.default_device(device):
        system = dj.analysis.linearize(structure, start)
        bonded = dj.analysis.linearize(structure, start, friction=False)
    stamp(t0, f"case 48 linearized with and without its friction, {system.stiffness.n} dofs, on {device.platform}")

    want = CASE_48[np.argmax(CASE_48.real)]
    result = {"dofs": int(system.stiffness.n), "modes": MODES, "shift": SHIFT, "device": device.platform,
              "reference_unstable": [float(want.imag / (2 * np.pi)), float(want.real)], "runs": []}
    # first, from scratch (the compiled programs cold): the defaults of the homotopy, then Arnoldi
    whole = {} if args.no_whole else {"homotopy, defaults": dict(method="homotopy"), "arnoldi": dict(method="arnoldi")}
    for name, chosen in whole.items():
        settings = dj.analysis.modal_settings(symmetric=False, sigma=SHIFT, **chosen)
        began = time.perf_counter()
        with jax.default_device(device):
            cea = dj.analysis.modal_analysis(system.stiffness, system.mass, MODES, C=system.damping,
                                             nominal=(bonded.stiffness, bonded.mass)
                                             if chosen["method"] == "homotopy" else None, settings=settings)
            lam = np.asarray(cea.eigenvalues)
        seconds = time.perf_counter() - began
        gap = max(np.abs(lam - z).min() / abs(z) for z in CASE_48)
        j = int(np.argmax(lam.real))
        result[name] = {"seconds": round(seconds, 1), "unstable": [float(lam[j].imag / (2 * np.pi)),
                                                                   float(lam[j].real)], "gap": float(gap)}
        stamp(t0, f"{name}: unstable {lam[j].imag / (2 * np.pi):.4f} Hz, Re {lam[j].real:.4f} 1/s, largest "
                  f"|d lambda| / |lambda| {gap:.1e}; {seconds:.0f} s in all")
    real = {}                                       # the real modes of each number, computed by the first order
    eigsh = _homotopy._eigsh

    def kept(K0, M0, nm, options):
        if nm not in real:
            began = time.perf_counter()
            real[nm] = jax.block_until_ready(eigsh(K0, M0, nm, options))
            real[f"{nm} s"] = time.perf_counter() - began
        return real[nm]

    _homotopy._eigsh = kept
    for nm in args.real_modes:
        for order in args.orders:
            settings = dj.analysis.modal_settings(method="homotopy", symmetric=False, sigma=SHIFT,
                                                  homotopy_order=order, real_modes=nm)
            began = time.perf_counter()
            with jax.default_device(device):
                cea = dj.analysis.modal_analysis(system.stiffness, system.mass, MODES, C=system.damping,
                                                 nominal=(bonded.stiffness, bonded.mass), settings=settings)
                lam = np.asarray(cea.eigenvalues)
            seconds = time.perf_counter() - began
            first = order == args.orders[0]
            gap = max(np.abs(lam - z).min() / abs(z) for z in CASE_48)
            j = int(np.argmax(lam.real))
            run = {"real_modes": nm, "order": order, "seconds": round(seconds - (real[f"{nm} s"] if first else 0.0),
                                                                     1),
                   "unstable": [float(lam[j].imag / (2 * np.pi)), float(lam[j].real)], "gap": float(gap)}
            if first:
                run["real_modes_s"] = round(real[f"{nm} s"], 1)
            result["runs"].append(run)
            stamp(t0, f"{nm} real modes, order {order}: unstable {run['unstable'][0]:.4f} Hz, Re "
                      f"{run['unstable'][1]:.4f} 1/s (Re {run['unstable'][1] / want.real - 1:+.1e}), largest "
                      f"|d lambda| / |lambda| {gap:.1e}; {run['seconds']:.0f} s"
                      + (f" and the real modes {run['real_modes_s']:.0f} s" if first else ""))
    result["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    stamp(t0, f"written {OUT}")


if __name__ == "__main__":
    main()
