"""The complex eigenvalue analysis of case 736 of the pin-disc on the reduced model of notebook 13 (task T02.5,
decision docs/decisions/2026-12-03-complex-eigenvalue-analysis.md): its threshold by ``jax.vmap`` over the pressing
force and the friction, and its unstable mode against the growth of transients.

    OPENBLAS_NUM_THREADS=8 taskset -c 0-38:2 python bench/bench_cea_case736.py [--cache PATH] [--device gpu]

The model is that of notebook 13 (``tests/test_reduced_cache.py::pin_disc``: the deck of ``HYTWIN_PINDISC``, case
736, the penalty, 50 modes: 1379 reduced dofs), pressed by a descent of the blade ends ``"ends.z"`` found by a Newton
on the normal force (its cell 22, here batched by ``jax.vmap``). At each (force, mu): the static, `linearize` of the
reduced model, the dense complex modes (`modal_analysis`, ``modal_settings(symmetric=False, method="dense")``); the
mode of the squeal is the one of largest Re lambda between 2.4 and 2.9 kHz.

- the force from 195 to 210 N (16 values) at mu = 0.46576008, then mu from 0.44 to 0.49 (11 values) at 202.07 N:
  sigma, the frequency and the closed pairs of each, one ``jax.vmap`` each (the descents first, by a batched Newton);
- the transients of notebook 13 at 200 and 202.07 N (its seed, 0.3 mm/s of the pad face along z; 1 us steps,
  generalized-alpha rho_inf 0.5, saved every 10 us), the disc at its speed (200 rpm) and 100 times faster (the value
  ``"rub.drive"``; the steady sliding, so the static and the CEA, do not depend on it): the modal coordinate of the
  mode of the squeal, eta = psi^T ((lambda M + C) (q - q_0) + M q'), psi its left mode (``left_modes``, psi^T (2
  lambda M + C) phi = 1: eta = a e^(lambda t) for the linearized motion, whatever the other modes do), its log
  fitted from 1 to 6 ms (the linear phase: its rate over 1 ms is constant there within 0.5 %; the growth saturates
  from 8 ms at 202.07 N, from 15 ms at 200 N), against the sigma of the CEA. At 200 rpm the transient follows the
  direction of the slip V - u' and the friction damps the motion across the sliding by mu N / |V| per pair, which
  the steady sliding of the CEA omits (as the thesis); 100 times faster that damping is 100 times smaller.

The reduced model is that of the chain of notebook 13 (50 modes and the static modes of the contact and of the loads,
orthonormal in K, `dj.reduction`): its modes and its static basis are read from the files of the folder ``--cache``
when they hold them (``cache=`` of `analysis.modal_analysis` and `reduction.static_basis`; default
examples/results/cea_case736/, ignored by git), else computed and written there (the times in the decision
docs/decisions/2026-12-03-reduction-basis.md). ``--device gpu``
runs the analyses on the GPU (the model on the CPU, put on the card; XLA_PYTHON_CLIENT_PREALLOCATE=false). Results:
bench/results/cea_case736.json and its figure bench/results/cea_case736.png.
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
import time  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "meshes")]   # this checkout, the setup of notebook 13
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import dyna_jax as dj  # noqa: E402

OUT = Path(__file__).parent / "results" / "cea_case736.json"
MU = 0.46576008                                   # case 736
FORCES = np.linspace(195.0, 210.0, 16)            # N
FRICTIONS = np.linspace(0.44, 0.49, 11)
BAND = (2.4e3, 2.9e3)                             # Hz: the mode of the squeal
#: The transients of notebook 13: the seed (m/s), the step (s), the duration (s) and the window of the fit (s) of
#: each force (N); the transient of 202.07 N saturates from about 25 ms, that of 200 N from about 40 ms.
SEED, STEP, SAVE = 3e-4, 1e-6, 10           # m/s, s, steps between the saved instants
TRANSIENTS = {202.07: 0.020, 200.0: 0.030}   # the duration (s) of each force (N): until the growth saturates
FASTER = 100.0                               # the disc 100 times faster
WINDOW = (1e-3, 6e-3)                        # s: the fit of the growth


def stamp(t0, text):
    print(f"[{time.perf_counter() - t0:7.0f} s] {text}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache", default=str(ROOT / "examples" / "results" / "cea_case736"))
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    root = os.environ.get("HYTWIN_PINDISC")
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        sys.exit("set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    from test_reduced_cache import pin_disc

    t0 = time.perf_counter()
    structure = pin_disc(Path(root)).build()
    K, M = structure.stiffness(), structure.mass()
    modal = dj.analysis.modal_analysis(K, M, 50, cache=Path(args.cache) / "modes.npz")
    static = dj.reduction.static_basis(structure, ["rub", "loads"], cache=Path(args.cache) / "static.npz")
    basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=K)
    del static
    reduced = dj.reduction.reduce(basis, structure)
    del basis
    stamp(t0, f"the reduced model: {reduced.n_dofs} dofs")
    device = jax.devices(args.device)[0]
    reduced = jax.device_put(reduced, device)
    pad = reduced.rows("CONTACTNODE")
    dense = dj.analysis.modal_settings(symmetric=False, method="dense")

    # the reduced model is an argument of the compiled functions, never a constant of their programs
    def normal(reduced, values, z):
        return jnp.sum(dj.analysis.static_analysis(reduced, {**values, "ends.z": z}).contact.force[pad, 2])

    @jax.jit
    def force_and_slope(reduced, values, z):
        return jax.jvp(partial(normal, reduced, values), (z,), (jnp.ones_like(z),))

    def descents(forces, frictions):
        """The descent ``"ends.z"`` of each (force, mu), by a Newton batched by jax.vmap."""
        forces, values = jnp.asarray(forces), {"rub.friction": jnp.asarray(frictions)}
        z = jnp.full(forces.shape, float(structure.values["ends.z"]))
        batched = jax.vmap(force_and_slope, in_axes=(None, 0, 0))
        for newton in range(12):
            value, slope = batched(reduced, values, z)
            if float(jnp.max(jnp.abs(value - forces) / forces)) < 1e-7:     # the static: ~5e-9
                return z, newton
            z = z + (forces - value) / slope
        raise RuntimeError(f"the batched pressing did not converge: {np.asarray(value)}")

    @jax.jit
    def squeal(reduced, values):
        """(sigma, the frequency (Hz), the closed pairs) of the mode of the squeal at ``values``."""
        static = dj.analysis.static_analysis(reduced, values)
        system = dj.analysis.linearize(reduced, static)
        lam = dj.analysis.modal_analysis(system.stiffness, system.mass, 40, C=system.damping,
                                         settings=dense).eigenvalues
        f = lam.imag / (2 * jnp.pi)
        k = jnp.argmax(jnp.where((f > BAND[0]) & (f < BAND[1]), lam.real, -jnp.inf))
        return lam.real[k], f[k], jnp.sum(static.contact.status > 0)

    result = {"mu": MU, "reduced_dofs": int(reduced.n_dofs), "device": args.device}
    with jax.default_device(device):
        for name, forces, frictions in (("force", FORCES, np.full(FORCES.shape, MU)),
                                        ("friction", np.full(FRICTIONS.shape, 202.07), FRICTIONS)):
            start = time.perf_counter()
            z, newton = descents(forces, frictions)
            pressed = time.perf_counter() - start
            sigma, f, closed = jax.vmap(squeal, in_axes=(None, 0))(
                reduced, {"rub.friction": jnp.asarray(frictions), "ends.z": z})
            sigma, f, closed = np.asarray(sigma), np.asarray(f), np.asarray(closed)
            result[f"sweep_{name}"] = {"force": forces.tolist(), "friction": frictions.tolist(),
                                       "ends_z": np.asarray(z).tolist(), "sigma": sigma.tolist(), "hz": f.tolist(),
                                       "closed": closed.tolist(), "newton": newton,
                                       "pressing_s": round(pressed, 1),
                                       "cea_s": round(time.perf_counter() - start - pressed, 1)}
            stamp(t0, f"the sweep over the {name}: {forces.size} cases, {newton} batched Newton steps; sigma "
                      f"{np.round(sigma, 1).tolist()}; closed pairs {closed.tolist()}")

        settings = dj.analysis.transient_settings(rho_inf=0.5, substeps=SAVE)

        @jax.jit
        def transient(reduced, start, values, instants):
            return dj.analysis.transient_analysis(reduced, values, {"time": instants}, start, settings=settings)

        @jax.jit
        def cea(reduced, values):
            """The static, its linearized system and the dense complex modes (40) at ``values``."""
            static = dj.analysis.static_analysis(reduced, values)
            system = dj.analysis.linearize(reduced, static)
            return static, system, dj.analysis.modal_analysis(system.stiffness, system.mass, 40,
                                                              C=system.damping, settings=dense)

        drive = jnp.asarray(structure.values["rub.drive"])
        m = reduced.n_dofs
        result["transients"] = {}
        for force, duration in TRANSIENTS.items():
            (z,), _ = descents(np.array([force]), np.array([MU]))
            static, system, modes = cea(reduced, {"rub.friction": jnp.float64(MU), "ends.z": z})
            lam = np.asarray(modes.eigenvalues)
            f = lam.imag / (2 * np.pi)
            k = int(np.argmax(np.where((f > BAND[0]) & (f < BAND[1]), lam.real, -np.inf)))
            psi = np.asarray(modes.left_modes[:, k])
            M, C = np.asarray(system.mass), np.asarray(system.damping)
            instants = jnp.arange(round(duration / STEP / SAVE) + 1) * STEP * SAVE
            t = np.asarray(instants)
            runs = {}
            for times in (1.0, FASTER):
                start = time.perf_counter()
                run = transient(reduced, static, {"ends.z": z, "seed.z": jnp.float64(SEED), "rub.drive": times * drive},
                                instants)
                q, v = (np.asarray(x)[:, :m] for x in (run.state.displacement, run.state.velocity))
                eta = ((q - q[0]) @ (lam[k] * M + C).T + v @ M.T) @ psi          # [n_t]
                seconds = time.perf_counter() - start
                size = np.abs(eta)
                window = (t >= WINDOW[0] - 1e-9) & (t <= WINDOW[1] + 1e-9)
                rate, _ = np.polyfit(t[window], np.log(size[window]), 1)
                hz = np.polyfit(t[window], np.unwrap(np.angle(eta[window])), 1)[0] / (2 * np.pi)
                runs[f"drive x{times:g}"] = {"growth": float(rate), "hz": float(hz), "window_s": list(WINDOW),
                                             "seconds": round(seconds, 1), "t_ms": (1e3 * t[::10]).tolist(),
                                             "eta": (size[::10] / size[0]).tolist()}   # every 0.1 ms
                stamp(t0, f"{force} N, the disc x{times:g}: the CEA sigma {lam[k].real:.2f} 1/s at {f[k]:.2f} Hz; "
                          f"the transient grows at {rate:.2f} 1/s ({rate / lam[k].real - 1:+.2%}) at {hz:.2f} Hz "
                          f"from {1e3 * WINDOW[0]:g} to {1e3 * WINDOW[1]:g} ms; {seconds:.0f} s")
            result["transients"][str(force)] = {"sigma_cea": float(lam[k].real), "hz_cea": float(f[k]),
                                                "closed": int(np.sum(np.asarray(static.contact.status) > 0)), **runs}
    result["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    figure(result, OUT.with_suffix(".png"))
    stamp(t0, f"written {OUT} and its figure")


def figure(result, path):
    """sigma against the force and against mu; the envelopes of the transients against e^(sigma t)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, gray = "#2a78d6", "#eb6834", "#8c8b85"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, name, key, label in ((axes[0], "force", "force", "pressing force (N)"),
                                 (axes[1], "friction", "friction", "friction coefficient mu")):
        sweep = result[f"sweep_{name}"]
        ax.axhline(0.0, color=gray, lw=0.8)
        ax.plot(sweep[key], sweep["sigma"], "o-", color=blue)
        ax.set(xlabel=label, ylabel="sigma of the mode at 2.7 kHz (1/s)")
        twin = ax.twinx()
        twin.step(sweep[key], sweep["closed"], where="mid", color=gray, lw=1.0)
        twin.set_ylabel("closed pairs", color=gray)
    axes[0].set_title(f"mu = {result['mu']}")
    axes[1].set_title("202.07 N")
    ax = axes[2]
    for (force, run), color in zip(result["transients"].items(), (orange, blue)):
        for key, style in (("drive x1", "-"), (f"drive x{FASTER:g}", ":")):
            t = np.asarray(run[key]["t_ms"])
            ax.semilogy(t, run[key]["eta"], style, color=color, lw=1.0,
                        label=f"{force} N, the disc {key.split()[1]}")
        end = run["drive x1"]["window_s"][1] * 1e3
        inside = t <= 2 * end                                   # past the fit: the saturation
        ax.semilogy(t[inside], np.exp(run["sigma_cea"] * t[inside] / 1e3), "--", color="black", lw=0.8)
    ax.set(xlabel="t (ms)", ylabel="|eta(t)| / |eta(0)|",
           title="modal coordinate; dashed: e^(sigma t), the CEA")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
