"""The profile of a step of central differences (task P4 of the plan ``docs/plans/2026-11-28-performance.md``): the
primitives of the jaxpr of one step, the fusions, copies and scatters of the compiled body of the time loop, and the
ablations, each variant a monkeypatch made here (never in the library), timed on the beam of the suite against the
loop by hand (`cases.HandLeapfrog`), at the same steps. Reusable by P6 (the batches).

    python bench/explicit_ablations.py counts --sizes 2              # the jaxpr and HLO counts of a step (no timing)
    python bench/explicit_ablations.py time --device cpu --sizes 4,16 --variants A0,A1,A2,A3
    python bench/explicit_ablations.py time --device gpu --sizes 4,16,32

The timings take the bench lock of the suite (``flock`` on ``~/.cache/dyna_jax/perf.lock``) and its socket (the least
busy, or ``--socket``), as ``bench/suite.py`` does: one bench at a time on the machine (the skill of performance,
section 2). Each variant runs in its own subprocess (the environment set before jax, cold), its first call
(compilation included) and the best of ``--repeats`` warm calls, until ``jax.block_until_ready``; its result is the tip
deflection of the last instant, compared with that of A1 (dyna_jax as it is).

The variants (the table of the task, section 5.1):

* ``A0`` the loop by hand (`cases.HandLeapfrog`, ``jax.lax.scan``): the speed oracle;
* ``A1`` dyna_jax as it is (``transient_analysis`` as the user calls it, without ``jax.jit`` around it);
* ``A1j`` dyna_jax under ``jax.jit`` (the values an argument): the call without the prologue of ``transient_analysis``;
* ``A1q`` A1 with the logger of dyna_jax below INFO (no settings message: the stable step not computed eagerly);
* ``A2`` ``diffeqsolve`` with a trivial solver (y <- y + h on an array of the size of u) and the controller and saves
  of dyna_jax (`PathSteps` at the stable step, ``SaveAt(ts=time, fn=...)``): the floor of Diffrax's loop;
* ``A3`` `CentralDifference` alone, without `_Balanced` nor `_HeldWork`: the cost of the energy balance;
* ``A4`` without ``observe`` (every field saved);
* ``A5`` the beam damped (``Setup.damping(mass=alpha, stiffness=beta)``); ``A5w`` damped without the
  work of the damping in `balanced` (the dissipated energy zero);
* ``A6`` the internal force by the einsum of `cases.HandLeapfrog` instead of the gradient of the energy (for P5);
* ``A7`` the lumped masses computed once (`inertia` a product); ``A8`` the constant loads computed once; ``A9``
  ``inverse_mass`` a masked product (no ``restrict`` nor ``expand``: Mp, not kept); ``A10`` `_Balanced` instead of
  `_HeldWork`; ``A11`` one finiteness reduction instead of five: these five are the changes of the task, measured as the
  commits of its branch (``--tree`` a checkout of main, then of the branch at each change), not as patches;
* ``A12`` (GPU) A1 with ``XLA_FLAGS=--xla_gpu_enable_command_buffer=FUSION,CUBLAS,WHILE,CONDITIONAL`` (CUDA graphs
  with conditional nodes), ``A12h`` the loop by hand with them.

``--tree`` measures the dyna_jax of another checkout (its ``bench/cases.py`` and its library; this script stays the
instrument): ``python bench/explicit_ablations.py time --tree ~/wt/dyna_jax-<base> ...``.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: The checkout measured (``--tree``, passed to the children by the environment): its bench/cases.py puts its own
#: dyna_jax first on sys.path.
TREE = Path(os.environ.get("ABLATION_TREE", ROOT)).resolve()
sys.path.insert(0, str(TREE / "bench"))
MARK = "@@ablation@@"
VARIANTS = ("A0", "A1", "A1i", "A1j", "A2", "A3", "A4", "A5", "A5w", "A6", "A12", "A12h")
#: The variants of the branch of P4 only: one of its changes undone (R*: the lumped masses, the loads, the imposed
#: displacements, `_HeldWork`, the work of the damping, eigh on the CPU, the step in the trace; R5m and R5d on the
#: damped beam), the inverse of the mass as a masked product (Mp, not kept) and (c), one reduction of finiteness (C1,
#: R5c on the damped beam).
BRANCH = ("Rm", "Rf", "Mp", "Rl", "Rb", "Rd", "Rs", "Rq", "C1", "R5m", "R5d", "R5c")
COMMAND_BUFFERS = "--xla_gpu_enable_command_buffer=FUSION,CUBLAS,WHILE,CONDITIONAL"


# ------------------------------------------------------------------------------------------------ the capture
class _Captured(Exception):
    pass


@contextlib.contextmanager
def _raw_transient():
    """`analysis.transient._transient` without its ``eqx.filter_jit`` and ``diffrax.diffeqsolve`` raising
    `_Captured` with its arguments: the system, the solver, the controller, y0 and the saves that dyna_jax builds."""
    import diffrax as dfx

    from dyna_jax.analysis import transient as T

    jitted, solve = T._transient, dfx.diffeqsolve

    def capture(term, solver, **kwargs):
        raise _Captured(dict(term=term, solver=solver, **kwargs))

    T._transient, dfx.diffeqsolve = jitted.__wrapped__, capture
    try:
        yield
    finally:
        T._transient, dfx.diffeqsolve = jitted, solve


def captured(structure, values, path, settings, observe) -> dict:
    """The arguments of ``diffrax.diffeqsolve`` of ``transient_analysis(structure, values, path, settings=settings,
    observe=observe)``, concrete (the prologue run eagerly)."""
    import dyna_jax as dj
    with _raw_transient():
        try:
            dj.analysis.transient_analysis(structure, values, path, settings=settings, observe=observe)
        except _Captured as found:
            return found.args[0]
    raise RuntimeError("diffeqsolve was not called")


# ------------------------------------------------------------------------------------------------ the counts
def _primitives(jaxpr, counter: Counter) -> Counter:
    """The primitives of a jaxpr and of its sub-jaxprs (pjit, cond branches, custom rules...)."""
    import jax.extend.core as core

    for eqn in jaxpr.eqns:
        counter[eqn.primitive.name] += 1
        for param in eqn.params.values():
            for sub in (param if isinstance(param, (tuple, list)) else (param,)):
                if isinstance(sub, core.ClosedJaxpr):
                    _primitives(sub.jaxpr, counter)
                elif isinstance(sub, core.Jaxpr):
                    _primitives(sub, counter)
    return counter


def step_counts(found: dict) -> Counter:
    """The primitives of the jaxpr of one step of the solver of ``found`` (`captured`), its arrays (y, the solver
    state, the inexact arrays of the system) arguments of the trace: no constant folded into the counts."""
    import equinox as eqx
    import jax

    term, solver, args, y0 = found["term"], found["solver"], found["args"], found["y0"]
    t0 = found["t0"]
    t1 = t0 + 1e-9
    state = solver.init(term, t0, t1, y0, args)
    dynamic, static = eqx.partition(args, eqx.is_inexact_array)

    def step(y, s, dynamic):
        return solver.step(term, t0, t1, y, eqx.combine(dynamic, static), s, False)

    closed = jax.make_jaxpr(step)(y0, state, dynamic)
    counter = _primitives(closed.jaxpr, Counter())
    counter["equations"] = sum(counter.values())
    return counter


_COMPUTATION = re.compile(r"^(?:ENTRY )?%?([\w.\-]+) .*\{\s*$")
_WHILE = re.compile(r"while\(.*condition=%?([\w.\-]+), body=%?([\w.\-]+)")
_CALLS = re.compile(r"(?:to_apply|calls|branch_computations)=\{?([%\w.\-, ]+)\}?")


def _computations(text: str) -> dict:
    """The computations of an HLO module text: name -> its instruction lines."""
    out, name = {}, None
    for line in text.splitlines():
        found = _COMPUTATION.match(line)
        if found and not line.startswith(" "):
            name = found.group(1)
            out[name] = []
        elif line.startswith("}"):
            name = None
        elif name is not None:
            out[name].append(line.strip())
    return out


def _reached(comps: dict, name: str, skip_whiles: bool = True) -> list:
    """The instruction lines run by the computation ``name`` and the calls and branches it makes (not inside fusions,
    not inside nested while loops when ``skip_whiles``)."""
    lines, seen, todo = [], set(), [name]
    while todo:
        current = todo.pop()
        if current in seen or current not in comps:
            continue
        seen.add(current)
        for line in comps[current]:
            lines.append(line)
            op = re.search(r"= \S+ (\w[\w\-]*)\(", line)
            op = op.group(1) if op else ""
            if op in ("fusion", "while") and (op == "fusion" or skip_whiles):
                continue
            for group in _CALLS.findall(line):
                todo += [g.strip().lstrip("%") for g in group.split(",") if g.strip()]
    return lines


def _op(line: str) -> str:
    found = re.search(r"= (?:\([^=]*\)|\S+) ([a-z][\w\-]*)\(", line)
    return found.group(1) if found else ""


def hlo_counts(text: str) -> dict:
    """The fusions, copies and scatters of the body of the time loop of a compiled module (the while loop whose body
    holds another while: Diffrax's saves) and of the loop of the saves, from ``compiled.as_text()``."""
    comps = _computations(text)
    loops = []
    for name, lines in comps.items():
        for line in lines:
            found = _WHILE.search(line)
            if found:
                loops.append((name, found.group(1), found.group(2)))
    bodies = {body for _, _, body in loops}
    out = {}
    for _, cond, body in loops:
        lines = _reached(comps, body)
        inner = [b for _, _, b in loops if any(f"body=%{b}" in line or f"body={b}" in line for line in lines)]
        ops = Counter(_op(line) for line in lines)
        scatters = ops["scatter"] + sum(1 for line in lines if _op(line) == "fusion" and "scatter" in line)
        key = "steps" if inner else ("saves" if body in bodies and any(body in i for i in [*bodies]) else body)
        entry = {"fusion": ops["fusion"], "copy": ops["copy"], "scatter_like": scatters, "while": ops["while"],
                 "conditional": ops["conditional"], "custom-call": ops["custom-call"],
                 "instructions": len(lines), "condition_instructions": len(_reached(comps, cond))}
        out.setdefault(key if key not in out else f"{key}:{body}", entry)
    return out


def counts(args) -> None:
    import jax
    import jax.numpy as jnp

    import cases
    import dyna_jax as dj

    results = {}
    for n in args.sizes:
        for damped in (False, True):
            model = cases.beam(n) if not damped else damped_beam(n)
            observe = cases.observe_tip(model.observed)
            path = {"time": jnp.linspace(0.0, 1e-4, cases.N_SAVE + 1)}
            settings = cases.central()
            found = captured(model.structure, None, path, settings, observe)
            c = step_counts(found)
            keys = ("scatter-add", "scatter", "gather", "dot_general", "is_finite", "select_n", "equations")
            row = {k: c.get(k, 0) for k in keys}
            values = {"steel.E": jnp.float64(cases.STEEL["E"]), "steel.rho": jnp.float64(cases.STEEL["rho"]),
                      "tip.z": jnp.float64(cases.TIP_FORCE)}
            if damped:
                values.update({"damping.mass": jnp.float64(ALPHA), "damping.stiffness": jnp.float64(BETA)})

            def tip(values, structure=model.structure):
                return dj.analysis.transient_analysis(structure, values, path, settings=settings,
                                                      observe=observe).observed["tip"]

            hlo = {}
            for device in args.devices:
                with jax.default_device(jax.devices(device)[0]):
                    on = jax.device_put(values, jax.devices(device)[0])
                    hlo[device] = hlo_counts(jax.jit(tip).lower(on).compile().as_text())
            results[f"n={n}{' damped' if damped else ''}"] = {"jaxpr": row, "hlo": hlo,
                                                              "solver": type(found["solver"]).__name__}
            print(json.dumps({f"n={n}{' damped' if damped else ''}": results[f"n={n}{' damped' if damped else ''}"]}),
                  flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


ALPHA, BETA = 1.0, 1e-6


def damped_beam(n: int):
    """The beam of the suite with one damping on every cell, alpha M + beta K (`ALPHA`, `BETA`)."""
    import numpy as np

    import cases

    import dyna_jax as dj
    mesh = cases.box(4 * n, n, n, 4.0, 1.0, 1.0)
    began = time.perf_counter()
    setup = dj.model.Setup(mesh)
    setup.material("steel", **cases.STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=cases.TIP_FORCE, total=True)
    setup.damping(mass=ALPHA, stiffness=BETA)
    structure = setup.build()
    nodes = np.asarray(mesh.nodes)
    x1 = np.asarray(mesh.node_sets["x1"])
    tip = int(x1[np.argmin(np.abs(nodes[x1, 1] - 0.5) + np.abs(nodes[x1, 2] - 0.5))])
    return cases.Model(mesh, structure, time.perf_counter() - began, tip)


# ------------------------------------------------------------------------------------------------ the variants
def trivial_solver():
    """A solver of Diffrax that makes y <- y + h, its interpolation that of the structural schemes (`_StepEnds`):
    what remains of a step of dyna_jax without any of its work (A2)."""
    from typing import ClassVar

    import diffrax as dfx

    from dyna_jax.integrators._schemes import _StepEnds

    class Trivial(dfx.AbstractSolver):
        term_structure: ClassVar = dfx.AbstractTerm
        interpolation_cls: ClassVar = _StepEnds

        def order(self, terms):
            return 2

        def init(self, terms, t0, t1, y0, args):
            return None

        def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
            y1 = y0 + (t1 - t0)
            return y1, None, dict(y0=y0, y1=y1), None, dfx.RESULTS.successful

        def func(self, terms, t0, y0, args):
            return y0

    return Trivial()


def floor_runner(model, path, dt):
    """A2: ``diffeqsolve`` of the trivial solver with dyna_jax's controller (`PathSteps` at ``dt``), saves (the tip
    at the instants and the end) and adjoint (447 checkpoints), y the size of u: the call to time."""
    import jax
    import jax.numpy as jnp

    shape = (model.structure.dofmap.n_nodes, model.structure.dofmap.dofs_per_node)
    solve, y0 = jax.jit(_floor(model, path)), jnp.zeros(shape)
    return lambda: solve(jnp.float64(dt), y0)


def _hand_internal(self, u):
    """A6: K u by the einsum of the stresses at the points (`cases.HandLeapfrog`), with dyna_jax's own geometry and
    values (leaves of the system: no constant folded), the isotropic law of the beam."""
    import jax.numpy as jnp

    s, out, eye = self.structure, jnp.zeros_like(u), jnp.eye(3)
    for conn, (dN, _), dV, (E, nu) in zip(s.topology.connectivities, s.geometry, s._weights(self.params),
                                          s._law_values(self.params)):
        lam = (E * nu / ((1 + nu) * (1 - 2 * nu)))[:, None, None, None]
        mu = (E / (2 * (1 + nu)))[:, None, None, None]
        grad = jnp.einsum("cai,cqaj->cqij", u[conn], dN)
        eps = 0.5 * (grad + jnp.swapaxes(grad, 2, 3))
        sig = lam * jnp.trace(eps, axis1=2, axis2=3)[..., None, None] * eye + 2 * mu * eps
        out = out.at[conn].add(jnp.einsum("cq,cqij,cqaj->cai", dV, sig, dN))
    return out


def _balanced_without_damping_work(self, t0, t1, y0, y1, cache=None, half=False, damping=None):
    """A5w: `_StructureSystem.balanced` with the energy dissipated by the damping left at zero (no work of C)."""
    import jax.numpy as jnp
    history = y1.history
    applied = self._applied(t1, y1.u, y1.a, y1.forces, y0.history)
    du = y1.u - y0.u
    work = jnp.vdot(du, 0.5 * (y0.history["applied"] + applied))
    energy = y0.history["energy"] + jnp.stack([jnp.zeros_like(work), work, jnp.zeros_like(work)])
    return {**history, "applied": applied, "energy": energy}


# the branch of P4 with one of its changes undone (``R*``: the share of each change), or with (c) (``C1``)
def _old_inertia(self, a):
    return self.structure._inertia(self.params, a, lumped=self.lumped)


def _old_damping(self, v):
    import jax.numpy as jnp
    if not self.damped:
        return jnp.zeros_like(v)
    return self.structure._damping_force(self.params, v, lumped=self.lumped)


def _old_external(self, t):
    return self.structure._external(self._at(t))


def _old_imposed(self, t):
    return self.structure._lifting(self._at(t))


def _masked_inverse_mass(self, r):
    """M^-1 r as a product on every dof, zero on the held ones, from the lumped masses of the system (Mp: what the
    branch of P4 does not keep)."""
    import jax.numpy as jnp
    inverse = 1.0 / self.masses[:, None]
    return inverse * r if self.held is None else jnp.where(self.held, 0.0, inverse * r)


def _old_balanced(self, t0, t1, y0, y1, cache=None, half=False, damping=None):
    """`_StructureSystem.balanced` of main: the work of the damping by a second force of the damping, C Delta u / h,
    and the dot product of zeros without damping."""
    import jax.numpy as jnp
    history = y1.history
    applied = self._applied(t1, y1.u, y1.a, y1.forces, y0.history)
    du = y1.u - y0.u
    work = jnp.vdot(du, 0.5 * (y0.history["applied"] + applied))
    if half:
        dissipated = jnp.vdot(_old_damping(self, du), du) / jnp.where(t1 > t0, t1 - t0, 1.0)
    else:
        dissipated = jnp.vdot(_old_damping(self, du), 0.5 * (y0.v + y1.v))
    parts = [jnp.zeros_like(work), work, dissipated]
    energy = y0.history["energy"] + jnp.stack(parts)
    return {**history, "applied": applied, "energy": energy}


def _one_finiteness(self, t0, t1, y0, args, solver_state):
    """`CentralDifference._advance` of the branch with one reduction of finiteness (C1): the sum of the arrays times
    zero, NaN when one entry is not finite (the rule of the five reductions, without an overflow)."""
    import diffrax as dfx
    import jax
    import jax.numpy as jnp

    from dyna_jax.integrators._schemes import _checked, _guarded
    from dyna_jax.integrators._system import SecondOrderState
    _checked(y0)
    system, (cache, last) = args, solver_state
    live = t1 > t0
    h = jnp.where(live, t1 - t0, last)
    cache = system.prepare(t1, None, y0.u, y0.history, cache)
    v_half = y0.v + 0.5 * h * y0.a
    u = system.advance(y0.u, h * v_half)
    if system.held is not None:
        u = jnp.where(system.held, system.imposed(t1), u)
        v_half = jnp.where(system.held, (u - y0.u) / h, v_half)
    forces, damping = system.forces_and_damping(t1, u, v_half, y0.history, cache)
    a = system.inverse_mass(-forces)
    v = v_half + 0.5 * h * a
    history = system.update((t0, y0.u, y0.v), (t1, u, v), y0.history, cache)
    counts = y0.counts + jnp.asarray([0.0, 1.0], y0.counts.dtype)
    leaves = (u, v, forces, *jax.tree.leaves(history))
    same = [x for x in leaves if x.shape == u.shape]
    other = [x for x in leaves if x.shape != u.shape]
    total = sum(x * 0.0 for x in same).sum() + sum((x * 0.0).sum() for x in other)
    finite = jnp.isfinite(total)
    y1 = _guarded(live, SecondOrderState(u, v, a, forces, history, counts), y0)
    result = dfx.RESULTS.where(live & ~finite, dfx.RESULTS.nonfinite, dfx.RESULTS.successful)
    return y1, None, dict(y0=y0, y1=y1), (cache, h), result, damping


def patch(variant: str) -> None:
    """The monkeypatch of ``variant``, in this child process only."""
    import jax.numpy as jnp

    from dyna_jax.analysis import _explicit
    from dyna_jax.analysis import _transient_system as TS
    from dyna_jax.integrators import _schemes

    system = TS._StructureSystem
    if variant == "A3":
        _explicit._Balanced = _explicit._HeldWork = lambda scheme: scheme
    elif variant == "A5w":
        system.balanced = _balanced_without_damping_work
    elif variant == "A6":
        system._internal = _hand_internal
    elif variant in ("Rm", "R5m"):                       # the lumped masses at each step
        system.inertia, system._damping = _old_inertia, _old_damping
    elif variant == "Rf":                                # the loads at each step
        system._external = _old_external
    elif variant == "Mp":                                # M^-1 as a masked product (not kept: Kvaerno5)
        system.inverse_mass = _masked_inverse_mass
    elif variant == "Rl":                                # the imposed displacements at each step
        system.imposed = _old_imposed
    elif variant == "Rb":                                # _HeldWork on a fixed support
        _explicit._moving = lambda s: s.held is not None
    elif variant in ("Rd", "R5d"):                       # the work of the damping by a second force
        system.forces_and_damping = lambda self, t, u, v, history, cache: (self.forces(t, u, v, history, cache), None)
        system.balanced = _old_balanced
    elif variant == "Rs":                                # the largest eigenvalue by eigh on the CPU too
        _explicit._largest = lambda A: jnp.linalg.eigvalsh(A)[..., -1]
    elif variant == "Rq":                                # the stable step in the trace of the analysis
        _explicit._concrete_step = lambda *args, **kwargs: None
    elif variant in ("C1", "R5c"):
        _schemes.CentralDifference._advance = _one_finiteness


def child(spec: dict) -> None:
    """One measure in this fresh process: ``{"variant", "device", "n", "repeats", "hint"}``; prints ``MARK + json``."""
    import logging

    import jax
    import jax.numpy as jnp

    import cases
    import dyna_jax as dj

    variant, n = spec["variant"], spec["n"]
    logging.getLogger("dyna_jax").setLevel(logging.INFO if variant == "A1i" else logging.WARNING)
    line = {**{k: spec[k] for k in ("variant", "device", "n")}, "dyna_jax": str(Path(dj.__file__).parents[1]),
            "xla_flags": os.environ.get("XLA_FLAGS", "")}
    device = cases.on(spec["device"])
    with jax.default_device(device):
        damped = variant in ("A5", "A5w", "R5m", "R5d", "R5c")
        model = damped_beam(n) if damped else cases.beam(n)
        structure, settings = model.structure, cases.central()
        observe = cases.observe_tip(model.observed)
        patch(variant)
        cases.HINT = spec.get("hint")
        path, k, dt = cases.explicit_path(structure, observe, None, cases.STEPS[spec["device"]], cases.N_SAVE)
        line.update(free_dofs=model.free_dofs, steps=cases.N_SAVE * k, dt=dt, probe=cases.PROBED)
        if variant in ("A0", "A12h"):
            hand = jax.jit(cases.HandLeapfrog(model).runner(dt, k, cases.N_SAVE))
            E = jnp.float64(cases.STEEL["E"])
            run, tip = (lambda: hand(E)), (lambda out: out[-1])
        elif variant == "A2":
            run, tip = floor_runner(model, path, dt), (lambda out: out[-1])
        elif variant == "A1j":
            jitted = jax.jit(lambda s: dj.analysis.transient_analysis(s, None, path, settings=settings,
                                                                      observe=observe).observed["tip"])
            run, tip = (lambda: jitted(structure)), (lambda out: out[-1])
        else:
            who = None if variant == "A4" else observe

            def run():
                return dj.analysis.transient_analysis(structure, None, path, settings=settings, observe=who)

            def tip(out):
                return out.displacement[-1, model.observed, 2] if who is None else out.observed["tip"][-1]
        start = time.perf_counter()
        out = jax.block_until_ready(run())
        line["first_s"] = time.perf_counter() - start
        warm = []
        for _ in range(spec["repeats"]):
            start = time.perf_counter()
            out = jax.block_until_ready(run())
            warm.append(time.perf_counter() - start)
        line["warm_s"] = warm
        line["best_s"] = min(warm)
        line["ms_per_step"] = 1e3 * min(warm) / line["steps"]
        line["tip"] = float(tip(out))
    print(MARK + json.dumps(line, default=float), flush=True)


def _floor(model, path):
    """The function of A2 to jit (dt, y0) -> the tip at the instants."""
    import diffrax as dfx
    import jax.numpy as jnp

    from dyna_jax.analysis import _explicit
    from dyna_jax.integrators._schemes import PathSteps

    time_, tip, solver = path["time"], model.observed, trivial_solver()
    saveat = dfx.SaveAt(subs=[dfx.SubSaveAt(ts=time_, fn=lambda t, y, args: y[tip, 2]), dfx.SubSaveAt(t1=True)])
    term = dfx.ODETerm(lambda t, y, args: jnp.zeros_like(y))          # never called by the trivial solver

    def run(dt, y0):
        return dfx.diffeqsolve(term, solver, t0=time_[0], t1=time_[-1], dt0=None, y0=y0, saveat=saveat,
                               stepsize_controller=PathSteps(time_, dt=dt), max_steps=None,
                               adjoint=dfx.RecursiveCheckpointAdjoint(checkpoints=_explicit.CHECKPOINTS)).ys[0]
    return run


def spawn(spec: dict, timeout: float) -> dict:
    import suite
    env = suite.child_environment(spec["device"])
    env["ABLATION_TREE"] = str(TREE)
    env["PYTHONPATH"] = os.pathsep.join([str(TREE), str(TREE / "bench")])
    if spec["variant"] in ("A12", "A12h"):
        env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + COMMAND_BUFFERS).strip()
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "child", json.dumps(spec)]
    try:
        done = subprocess.run(command, cwd=TREE, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {**spec, "status": "timeout"}
    found = [x[len(MARK):] for x in done.stdout.splitlines() if x.startswith(MARK)]
    if not found:
        return {**spec, "status": "failed", "error": " | ".join(done.stderr.strip().splitlines()[-4:])}
    return {**json.loads(found[-1]), "status": "ok"}


def timings(args) -> None:
    import suite

    lock = None if args.no_lock else suite.hold_lock(None)
    found = suite.sockets()
    if args.socket is None:
        busy = suite.busy_cpus(1.0)
        socket = min(found, key=lambda s: sum(busy.get(c, 0.0) for c in found[s]))
    else:
        socket = args.socket
    os.sched_setaffinity(0, found[socket])
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=TREE, capture_output=True,
                            text=True).stdout.strip()
    out = Path(args.out) if args.out else ROOT / "bench" / "results" / "explicit_ablations" / \
        f"{datetime.date.today().isoformat()}_{commit}_{args.device}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"tree {TREE} ({commit}), socket {socket}, out {out}", flush=True)
    try:
        for n in args.sizes:
            hints = {}
            for variant in args.variants:
                if variant in ("A12", "A12h") and args.device != "gpu":
                    continue
                key = variant in ("A5", "A5w", "R5m", "R5d", "R5c")
                spec = {"variant": variant, "device": args.device, "n": n, "repeats": args.repeats,
                        "hint": hints.get(key)}
                load = {"socket": socket, **suite.socket_load(found[socket])}
                if args.device == "gpu":
                    load["gpu"] = suite.gpu_query()
                result = {**spawn(spec, args.timeout), "load": load, "tree": str(TREE), "commit": commit,
                          "date": datetime.datetime.now().isoformat(timespec="seconds")}
                if result.get("probe") and not result["probe"].get("hint"):
                    hints[key] = {"tau": result["probe"]["tau"], "k": result["probe"]["k"]}
                with out.open("a") as handle:
                    handle.write(json.dumps(result, default=float) + "\n")
                print(f"{variant:5s} n={n:<3d} {result.get('status')} "
                      f"first {result.get('first_s', float('nan')):.2f} s "
                      f"best {result.get('best_s', float('nan')):.4f} s {result.get('ms_per_step', float('nan')):.4f} "
                      f"ms/step tip {result.get('tip')} busy {load.get('busy_cpus')} gpu {load.get('gpu')} "
                      f"{result.get('error', '')}", flush=True)
    finally:
        if lock is not None:
            lock.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("counts", help="the jaxpr and HLO counts of a step (no timing)")
    c.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",")], default=[2])
    c.add_argument("--devices", type=lambda s: s.split(","), default=["cpu"])
    c.add_argument("--out")
    t = sub.add_parser("time", help="the timings of the variants, under the bench lock")
    t.add_argument("--device", choices=("cpu", "gpu"), required=True)
    t.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",")], default=[4, 16])
    t.add_argument("--variants", type=lambda s: s.split(","), default=list(VARIANTS))
    t.add_argument("--repeats", type=int, default=3)
    t.add_argument("--socket", type=int)
    t.add_argument("--timeout", type=float, default=1800.0)
    t.add_argument("--out")
    t.add_argument("--no-lock", action="store_true", help="the caller holds the bench lock (flock -w)")
    h = sub.add_parser("child")
    h.add_argument("spec")
    args = parser.parse_args(argv)
    if args.command == "counts":
        counts(args)
    elif args.command == "time":
        timings(args)
    else:
        child(json.loads(args.spec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
