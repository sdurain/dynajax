"""The reduced complex eigenvalue analysis of the brake of Sadet et al. on the mesh of the paper (task T02.12,
decision docs/decisions/2026-12-17-reduced-cea.md): the bases built once at one friction, then the cost of one
friction against Arnoldi on the whole model.

    OPENBLAS_NUM_THREADS=8 flock ~/.cache/dyna_jax/perf.lock taskset -c 1-79:2 python bench/bench_cea_reduced_sadet.py
        [--mu-ref 0.6] [--mus 0.3 0.6 0.8] [--no-equal] [--device gpu]

The model is the brake of notebook 22 (``tests/test_homotopy.py::sadet_brake(held="plate")``: the pads held by their
plates, the bonds of Lagrange) on the mesh of the paper. At ``--mu-ref`` (0.6): the static, the tangent and the nominal
problem (``linearize(..., friction=False)``); N, the real modes of the nominal below 20 kHz; the basis of the homotopy
(``reduction.homotopy_basis``, order 3, 2N real modes: p vectors) and the classical bases of 2N and of p real modes
(``--no-equal`` skips the second), each timed. Then at each friction of ``--mus``: the static of the whole model,
Arnoldi on its whole tangent (N + 6 modes, the reference) and, for each basis, ``linearize(..., basis=V)`` and the
dense modes of the [m, m] matrices under one ``jax.jit`` (the first friction compiles it: its time is said apart).
Each basis: the largest |d lambda| / |lambda| and |d Re lambda| of its N lowest modes to the closest of Arnoldi, the
unstable modes of both; each friction, its open pairs and those whose status is not that of ``--mu-ref`` (the basis
holds the series of every friction at the statuses of its own: the decision). ``--device gpu`` runs it on the GPU
(LOBPCG and cuDSS for the bases, the static by ``backend="cudss"``, the dense eig of the reduced problem; the host
callbacks on the CPU; XLA_PYTHON_CLIENT_PREALLOCATE=false). Results: bench/results/cea_reduced_sadet_<device>.json
(``_mu<ref>`` before ``.json`` with another ``--mu-ref``).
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
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "meshes")]   # this checkout, the model of the tests
import jax  # noqa: E402

import dyna_jax as dj  # noqa: E402
from test_homotopy import sadet_brake  # noqa: E402

#: The band of the modes of interest (Hz), the order and the real modes per mode.
F_MAX, ORDER, PER_MODE = 20e3, 3, 2


def stamp(t0, text):
    print(f"[{time.perf_counter() - t0:7.0f} s] {text}", flush=True)


def equilibrium(structure, mu, device):
    """The static at the friction ``mu``: on the GPU the bordered systems of the bonds by cuDSS (their path there)."""
    backend = "cudss" if device.platform == "gpu" else None
    return dj.analysis.static_analysis(structure, friction(mu), backend=backend)


def friction(mu):
    return {"pad_in_rub.friction": mu, "pad_out_rub.friction": mu}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mu-ref", type=float, default=0.6, help="the friction where the bases are built")
    parser.add_argument("--mus", type=float, nargs="+", default=[0.3, 0.6, 0.8])
    parser.add_argument("--no-equal", action="store_true", help="skip the classical basis of p real modes")
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    jax.config.update("jax_enable_x64", True)
    device = jax.devices(args.device if args.device == "cpu" else "gpu")[0]
    MU_REF = args.mu_ref
    out = ROOT / "bench" / "results" / ("cea_reduced_sadet_" + device.platform
                                        + ("" if MU_REF == 0.6 else f"_mu{MU_REF:g}") + ".json")
    t0 = time.perf_counter()
    with jax.default_device(device):
        structure, _ = sadet_brake(held="plate")
        began = time.perf_counter()
        static = equilibrium(structure, MU_REF, device)
        system = dj.analysis.linearize(structure, static)
        bonded = dj.analysis.linearize(structure, static, friction=False)
        jax.block_until_ready((system.stiffness, bonded.stiffness))
        reference = np.asarray(static.contact.status)
        result = {"device": device.platform, "free_dofs": int(structure.dofmap.n_free),
                  "unknowns": int(system.stiffness.n), "mu_ref": MU_REF,
                  "static_and_tangents_s": round(time.perf_counter() - began, 1)}
        stamp(t0, f"{result['free_dofs']} free dofs, {result['unknowns']} unknowns once linearized, on "
                  f"{device.platform}; the static and both tangents at mu {MU_REF}: "
                  f"{result['static_and_tangents_s']:.0f} s")
        nominal = (bonded.stiffness, bonded.mass)
        began = time.perf_counter()
        band = np.asarray(dj.analysis.modal_analysis(*nominal, 100).frequencies)
        n = int(np.sum(band < F_MAX))
        assert n < 100, "more than 100 real modes below 20 kHz: compute more of them"
        result.update(modes=n, band_s=round(time.perf_counter() - began, 1))
        stamp(t0, f"N = {n} real modes below {F_MAX / 1e3:g} kHz ({result['band_s']:.0f} s for 100)")

        bases, built = {}, {}
        began = time.perf_counter()
        T = dj.reduction.homotopy_basis(system.stiffness, system.mass, n, C=system.damping, nominal=nominal,
                                        order=ORDER, real_modes=PER_MODE * n)
        bases["homotopy"], built["homotopy"] = system.free_dofs(T), time.perf_counter() - began
        p = T.shape[1]
        sizes = {"classical": PER_MODE * n} | ({} if args.no_equal else {"classical, equal size": p})
        for name, size in sizes.items():
            began = time.perf_counter()
            modes = dj.analysis.modal_analysis(*nominal, size).modes
            bases[name] = jax.block_until_ready(bonded.free_dofs(modes))
            built[name] = time.perf_counter() - began
        result["bases"] = {name: {"vectors": int(V.shape[1]), "built_s": round(built[name], 1)}
                           for name, V in bases.items()}
        for name, V in bases.items():
            stamp(t0, f"the basis {name}: {V.shape[1]} vectors, built in {built[name]:.0f} s")

        arnoldi = dj.analysis.modal_settings(symmetric=False)
        dense = dj.analysis.modal_settings(method="dense", symmetric=False)

        @jax.jit
        def reduced(structure, static, V):
            small = dj.analysis.linearize(structure, static, basis=V)
            return dj.analysis.modal_analysis(small.stiffness, small.mass, n + 6, C=small.damping,
                                              settings=dense).eigenvalues

        def lowest(values):
            values = np.asarray(values)
            return values[np.argsort(values.imag)[:n]]

        result["frictions"] = []
        for mu in args.mus:
            run = {"mu": mu}
            began = time.perf_counter()
            static = jax.block_until_ready(equilibrium(structure, mu, device))
            run["static_s"] = round(time.perf_counter() - began, 2)
            status = np.asarray(static.contact.status)
            run.update(open_pairs=int(np.sum(status == 0)), changed_pairs=int(np.sum(status != reference)))
            began = time.perf_counter()
            whole = dj.analysis.linearize(structure, static)
            want = np.asarray(dj.analysis.modal_analysis(whole.stiffness, whole.mass, n + 6, C=whole.damping,
                                                         settings=arnoldi).eigenvalues)
            run["arnoldi_s"] = round(time.perf_counter() - began, 2)
            exact = lowest(want)
            run["unstable"] = int(np.sum(exact.real > 0))
            for name, V in bases.items():
                began = time.perf_counter()
                lam = lowest(reduced(structure, static, V))
                near = want[np.abs(lam[:, None] - want[None, :]).argmin(axis=1)]
                run[name] = {"seconds": round(time.perf_counter() - began, 2),
                             "gap": float(np.max(np.abs(lam - near) / np.abs(near))),
                             "gap_re": float(np.max(np.abs(lam.real - near.real))),
                             "unstable": int(np.sum(lam.real > 0))}
            result["frictions"].append(run)
            stamp(t0, f"mu {mu}: {run['open_pairs']} pairs open, {run['changed_pairs']} not as at {MU_REF}; the "
                      f"static {run['static_s']:.1f} s, Arnoldi {run['arnoldi_s']:.1f} s "
                      f"({run['unstable']} unstable); " + "; ".join(
                          f"{name} {run[name]['seconds']:.1f} s, {run[name]['gap']:.1e}, Re {run[name]['gap_re']:.3g}"
                          f" 1/s, {run[name]['unstable']} unstable" for name in bases))
    result["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    stamp(t0, f"written {out}")


if __name__ == "__main__":
    main()
