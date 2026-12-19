"""The linear solves of the equilibrium with contact (task T01.7, decision
``docs/decisions/2026-11-29-contact-linear-solve.md``): host solves, Newton steps and time per step of the cases of the
task, the transient ones per time step, the static ones per increment, and their fields (to compare two checkouts).

    OPENBLAS_NUM_THREADS=1 taskset -c <one socket> python <checkout>/bench/bench_contact_solves.py [--cases a,b]
        [--out results.json] [--save fields.npz] [--repeats 2] [--device gpu] [--krylov]

Run from the root of the checkout measured (its ``dyna_jax``, ``tests/``, ``meshes/`` and ``oracle/`` go first on
``sys.path``): the cases are built by the helpers of the tests (`tests/test_transient_contact.py`,
`tests/test_contact_friction.py`), so that main and a branch run the same models. Each case is called once (its
compilation included, ``first_s``) and ``--repeats`` times more (``warm_s``, the best); the host solves are counted by
wrapping ``dyna_jax.linalg.factorization._solve_host`` before the case is traced (``jax.clear_caches`` first: a host
callback is bound at the trace), over one warm call. The cases (``--cases``, default all):

* ``incline``: the oracle's block posed on the incline of 20 degrees, mu 0.3 (it slides), 100 steps of 1e-4 s (135
  times the explicit step), the lumped mass (`tests/test_transient_contact.py`, ``incline``);
* ``plate``: the oracle's block thrown (1 mm above, (300, -150) mm/s) onto a deformable plate (40 x 2 mm of 1 mm
  quad4, E 100 times the block's, held at its bottom), mu 0.3, small sliding, 100 steps of 1e-4 s (the landing at
  5.6 ms and the first bounce);
* ``incline_grad``: ``jax.grad`` in mu of the travel of the block of ``incline`` after 40 steps (the reverse mode
  through Diffrax's checkpoints, whose number counts the cache of the solver: Woodbury's columns Z);
* ``frictionless``: the block posed on its springs without friction, pushed along the ground by a twentieth of its
  weight, 20 steps (``test_woodbury_against_the_conjugate_gradient_alone``);
* ``small_2d``, ``large_2d``: the polymer block sliding on the stiff plate (friction 0.2), small and large sliding, 200
  steps of 2e-4 s (``test_large_sliding_in_2d``);
* ``solid_3d``: the hex8 block sliding on the hex8 plate, small sliding, 50 steps (``sliding_block("small",
  solid=True)``);
* ``static_drag``: the hex8 block pressed and dragged along (1, 2, 0) / sqrt(5) on a rigid plane, every pair sliding,
  one increment (``test_full_sliding_in_3d_along_the_drag``);
* ``static_cattaneo``: the cylinder on the block of Cattaneo and Mindlin, pressed then dragged in 6 increments
  (``test_cattaneo_mindlin_partial_slip``);
* ``static_pressed``: the planar block pressed on the rigid line without friction, one increment (the frictionless
  statics).

``--device gpu`` runs on the GPU (``JAX_PLATFORMS=cuda,cpu``, ``"auto"`` then takes Jacobi: the block Jacobi on the
contact dofs after the task), with ``XLA_PYTHON_CLIENT_PREALLOCATE=false``; ``--krylov`` records the iterations of every
BiCGStab and conjugate gradient of the equilibria (the wrappers of `analysis.static`, through ``jax.debug.callback``:
slower, for the counts only). Writes a JSON line per case on stdout (``host_calls`` the host callbacks, ``host_solves``
their right-hand sides: the m columns of Woodbury's Z in one call), all of them in ``--out``, and with ``--save`` the
displacements of every case (``<case>`` [..., n_nodes, d]) in an npz.
"""
import os
import sys

os.environ["JAX_PLATFORMS"] = "cuda,cpu" if "--device" in sys.argv and "gpu" in sys.argv else "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"         # never take 75 % of the shared GPU
os.environ.setdefault("JAX_ENABLE_COMPILATION_CACHE", "false")       # first_s cold, as the harness measures it

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path.cwd()
for _sub in ("oracle", "meshes", "tests", ""):
    sys.path.insert(0, str(ROOT / _sub))

import diffrax as dfx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import dyna_jax as dj  # noqa: E402
from dyna_jax.analysis import static  # noqa: E402
from dyna_jax.linalg import factorization  # noqa: E402

import test_contact_friction as friction  # noqa: E402
import test_transient_contact as transient  # noqa: E402
import transient_contact_2d as tc  # noqa: E402
from box import rectangle  # noqa: E402
from disc import block as disc_block, combine, disc, mirrored  # noqa: E402

STEP = transient.STEP
CALLS = []
KRYLOV = []
_SOLVE = factorization._solve_host


def _counted(trans, handles, b):
    CALLS.append(int(np.prod(np.shape(b)[:-1])))         # the right-hand sides of the call (several under vmap)
    return _SOLVE(trans, handles, b)


def _recording(compute):
    """``compute`` of a wrapper of `analysis.static`, its iterations recorded in `KRYLOV` (one per solve and lane)."""
    def wrapped(self, state, vector, options):
        z, result, stats = compute(self, state, vector, options)
        jax.debug.callback(lambda k: KRYLOV.extend(np.ravel(k).tolist()), stats["num_steps"])
        return z, result, stats
    return wrapped


def _posed(friction_free=False, pushed=False):
    """The oracle's block posed on its springs, on the incline or (``pushed``) on the level ground."""
    blk = tc.block()
    K, _ = tc.matrices(blk)
    k = tc.stiffness(blk)
    load = blk.structure.load({"weight.x": 0.0, "weight.y": -tc.G} if pushed else tc.tilted())
    u = tc.posed(blk, K, k, load)
    return {"displacement": u.reshape(-1, 2), "velocity": jnp.zeros((blk.n_nodes, 2))}


def _plate_structure():
    """The oracle's block (its mesh, polymer, damping) above a deformable plate (40 x 2 mm of 1 mm quad4 at x from -10,
    y from -2 to 0, E 100 times the block's, held at its bottom): the contact "touch" of the block's bottom on the
    plate's top, mu 0.3, small sliding, the gravity along -y."""
    plate, body = rectangle(40, 2, 40.0, 2.0, origin=(-10.0, -2.0)), rectangle(20, 10, tc.L, tc.H)
    mesh = combine({"PLATE": plate, "BLOCK": body})
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=tc.E, nu=tc.NU, rho=tc.RHO)
    setup.assign("polymer", cells="BLOCK")
    setup.material("steel", E=100 * tc.E, nu=0.3, rho=7.8e-9)
    setup.assign("steel", cells="PLATE")
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("base", nodes="PLATE.y0", x=0.0, y=0.0)
    setup.gravity("weight", x=0.0, y=-tc.G)
    setup.damping(stiffness=tc.BETA)
    setup.contact("touch", slave="BLOCK.y0", master="PLATE.y1", friction=0.3)
    return mesh, setup.build()


def _transient_case(structure, values, n, start=None, step=STEP):
    t = jnp.linspace(0.0, n * step, n + 1)

    def run():
        return dj.analysis.transient_analysis(structure, values, {"time": t}, start, settings=transient.lumped())
    return run, n, "transient", structure.dofmap.n_free


def case(name):
    """``(run, units, kind, free dofs)``: the call, its time steps or increments, ``"transient"`` or ``"static"``."""
    if name == "incline":
        return _transient_case(transient.block(), {**tc.tilted(), "touch.friction": 0.3}, 100, _posed())
    if name == "incline_grad":
        structure, start = transient.block(), _posed()
        t = jnp.linspace(0.0, 40 * STEP, 41)
        weights = jnp.ones(structure.dofmap.n_nodes) / structure.dofmap.n_nodes

        def travel(mu):
            r = dj.analysis.transient_analysis(structure, {**tc.tilted(), "touch.friction": mu}, {"time": t}, start,
                                               settings=transient.lumped())
            return jnp.sum((r.displacement[-1, :, 0] - r.displacement[0, :, 0]) * weights)

        grad = jax.jit(jax.value_and_grad(travel))
        return (lambda: _Gradient(*grad(jnp.float64(0.3)))), 40, "gradient", structure.dofmap.n_free
    if name == "plate":
        mesh, structure = _plate_structure()
        blk = tc.block()
        u0, v0 = tc.thrown(blk)
        block_nodes = np.asarray(mesh.node_sets["BLOCK"])
        u = jnp.zeros((mesh.n_nodes, 2)).at[block_nodes].set(u0.reshape(-1, 2))
        v = jnp.zeros((mesh.n_nodes, 2)).at[block_nodes].set(v0.reshape(-1, 2))
        return _transient_case(structure, None, 100, {"displacement": u, "velocity": v})
    if name == "frictionless":
        return _transient_case(transient.block(friction=False), {"weight.x": 0.05 * tc.G}, 20, _posed(pushed=True))
    if name in ("small_2d", "large_2d"):
        _, structure = transient.sliding_block(name.split("_")[0])
        return _transient_case(structure, None, 200, step=2e-4)
    if name == "solid_3d":
        _, structure = transient.sliding_block("small", solid=True)
        return _transient_case(structure, None, 50, step=2e-4)
    if name == "static_drag":
        _, structure = friction.solid_block("hex8")
        drag = 0.05 * np.array([1.0, 2.0, 0.0]) / np.sqrt(5.0)
        return (lambda: dj.analysis.static_analysis(structure, {"press.x": drag[0], "press.y": drag[1]}), 1, "static",
                structure.dofmap.n_free)
    if name == "static_cattaneo":
        R, B, DELTA = friction.R, friction.B, friction.DELTA
        h = B / 10
        mesh = combine({"DISC": mirrored(disc(R, h, fine=1.5 * B)),
                        "BLOCK": mirrored(disc_block(R, R, 1.4 * h, fine=1.5 * B, top=-R))})
        setup = friction.setup_of(mesh)
        setup.displacement("base", nodes="BLOCK.BOTTOM", x=0.0, y=0.0)
        setup.displacement("press", nodes="DISC.TOP", x=0.0, y=-DELTA)
        setup.contact("touch", slave="DISC.ARC", master="BLOCK.TOP", penalty=friction.C, friction=0.5)
        structure = setup.build()
        drags = np.concatenate([[0.0], friction.DRAGS])
        path = {"press.x": drags, "press.y": np.full(drags.size, -DELTA)}
        free = structure.dofmap.n_free
        return (lambda: dj.analysis.static_analysis(structure, None, path)), drags.size, "static", free
    if name == "static_pressed":
        _, structure = friction.planar_block(friction=None)
        return (lambda: dj.analysis.static_analysis(structure)), 1, "static", structure.dofmap.n_free
    raise ValueError(f"unknown case {name!r}")


CASES = ("incline", "incline_grad", "plate", "frictionless", "small_2d", "large_2d", "solid_3d", "static_drag",
         "static_cattaneo", "static_pressed")


class _Gradient:
    """The value and the gradient of ``incline_grad``, as a result of the bench (its "displacement" both)."""

    def __init__(self, value, gradient):
        self.displacement = jnp.stack([value, gradient])
        self.iterations = jnp.zeros(1)


def measured(name, repeats):
    jax.clear_caches()
    run, units, kind, free = case(name)
    CALLS.clear()
    KRYLOV.clear()
    tic = time.perf_counter()
    result = run()
    jax.block_until_ready(result.displacement)
    first = time.perf_counter() - tic
    first_solves = sum(CALLS)
    first_calls, krylov = len(CALLS), list(KRYLOV)
    warm, solves, calls = [], first_solves, first_calls
    for _ in range(repeats):
        CALLS.clear()
        tic = time.perf_counter()
        result = run()
        jax.block_until_ready(result.displacement)
        warm.append(time.perf_counter() - tic)
        solves, calls = sum(CALLS), len(CALLS)
    iterations = np.asarray(result.iterations)
    if kind == "transient":
        ok = bool(np.all(np.asarray(result.status) == dfx.RESULTS.successful))
        newton = iterations[1:]                    # the Newton steps of each step (the start counts none)
    elif kind == "gradient":
        ok = bool(np.all(np.isfinite(np.asarray(result.displacement))))
        newton = np.zeros(1)
    else:
        ok = True
        newton = np.atleast_1d(iterations)
    row = {"case": name, "kind": kind, "units": units, "free_dofs": free,
           "successful": ok, "host_calls": calls, "host_calls_per_unit": calls / units, "host_solves": solves,
           "host_solves_per_unit": solves / units, "host_solves_first": first_solves,
           "newton_per_unit": float(newton.mean()), "newton_max": int(newton.max()), "first_s": first,
           "warm_s": min(warm) if warm else None, "ms_per_unit": 1e3 * min(warm) / units if warm else None,
           "device": jax.default_backend()}
    if krylov:
        row.update(krylov_solves=len(krylov), krylov_mean=float(np.mean(krylov)), krylov_max=int(np.max(krylov)))
    return row, np.asarray(result.displacement)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--out")
    parser.add_argument("--save")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
    parser.add_argument("--krylov", action="store_true")
    args = parser.parse_args()
    factorization._solve_host = _counted
    if args.krylov:
        for wrapper in (static._PreconditionedBiCGStab, static._PreconditionedCG):
            wrapper.compute = _recording(wrapper.compute)
    print(json.dumps({"dyna_jax": dj.__file__, "cpus": len(os.sched_getaffinity(0)),
                      "load": os.getloadavg(), "openblas": os.environ.get("OPENBLAS_NUM_THREADS")}), flush=True)
    rows, fields = [], {}
    for name in args.cases.split(","):
        try:
            row, u = measured(name, args.repeats)
            fields[name] = u
        except Exception as error:                  # the campaign goes on: the failure is a result
            row = {"case": name, "failed": f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"}
        row["load"] = os.getloadavg()[0]
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
    if args.save:
        np.savez(args.save, **fields)


if __name__ == "__main__":
    main()
