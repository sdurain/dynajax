"""The schemes of the library as Diffrax solvers, and the protocol of the second-order systems that they integrate.

Two uses:

- **A structure or matrices**: an analysis, the one command of the time (decisions
  ``docs/decisions/2026-12-04-one-transient.md`` and ``docs/decisions/2026-12-04-matrix-model.md``)::

      transient_analysis(structure, values, {"time": t, "tip.z": lambda t: load(t)}, settings=transient_settings())
      transient_analysis(model.MatrixModel(K, M, C, loads={"shaker": f}), None, {"time": t, "shaker.scale": s})

  its scheme chosen by name (``transient_settings(scheme="generalized-alpha", rho_inf=0.5)``, or
  ``"central-difference"`` on a structure): an instance of `GeneralizedAlpha` or `CentralDifference` is refused there.
- **A system of one's own** (a reduced model with a non-linearity, an oscillator with friction...): a subclass of
  `SecondOrderSystem`, integrated by ``diffrax.diffeqsolve`` with the term `TERM`, a scheme (`GeneralizedAlpha`,
  `CentralDifference`), the steps of `PathSteps` on the instants ``ts``, ``dt0=None``, ``max_steps`` at least the
  number of steps, ``SaveAt(ts=ts)`` (the ends of the steps, exact) and ``y0`` a `SecondOrderState` (task T09.4,
  decision ``docs/decisions/2026-12-16-public-protocol.md``). Diffrax keeps the time loop, the saves, the adjoints
  (``RecursiveCheckpointAdjoint`` by default, ``ForwardMode``, ``DirectAdjoint``; ``BacksolveAdjoint`` is refused),
  ``jax.vmap`` and the restarts.

The Duffing oscillator m a + c v + k u + k3 u^3 = cos(t) and its own Newton (run by ``tests/test_public_protocol.py``)::

    from typing import ClassVar

    import diffrax as dfx
    import jax
    import jax.numpy as jnp

    from dyna_jax.integrators import (TERM, GeneralizedAlpha, PathSteps, SecondOrderState, SecondOrderSystem,
                                      StepSolution)


    class Duffing(SecondOrderSystem):
        m: jax.Array                    # arrays: a system of new values compiles nothing again (a Python float
        c: jax.Array                    # is static for diffeqsolve: each new value would compile again)
        k: jax.Array
        k3: jax.Array
        held: ClassVar[None] = None     # no held dof

        def inertia(self, a):
            return self.m * a

        def inverse_mass(self, r):
            return r / self.m

        def forces(self, t, u, v, history, cache):
            return self.c * v + self.k * u + self.k3 * u**3 - jnp.cos(t)

        def step_solver(self, start, t, coefficients, predicted, b, history, cache):
            c_a, c_v, c_u = coefficients    # c_a m du + c_u F(t, u^ + du, v^ + (c_v / c_u) du) + b = 0
            u_hat, v_hat = predicted

            def newton(_, du):
                u, v = u_hat + du, v_hat + (c_v / c_u) * du
                residual = c_a * self.m * du + c_u * self.forces(t, u, v, history, cache) + b
                return du - residual / (c_a * self.m + c_v * self.c + c_u * (self.k + 3.0 * self.k3 * u**2))

            du = jax.lax.fori_loop(0, 6, newton, jnp.zeros_like(u_hat))
            forces = self.forces(t, u_hat + du, v_hat + (c_v / c_u) * du, history, cache)
            return StepSolution(du, forces, history, jnp.asarray(6), dfx.RESULTS.successful)


    system = Duffing(*(jnp.asarray(x) for x in (1.0, 0.1, 1.0, 0.5)))
    u0, v0 = jnp.array([0.1]), jnp.zeros(1)
    F0 = system.forces(0.0, u0, v0, None, None)
    y0 = SecondOrderState(u0, v0, system.inverse_mass(-F0), F0, None, jnp.zeros(2))
    ts = jnp.linspace(0.0, 10.0, 101)
    out = dfx.diffeqsolve(TERM, GeneralizedAlpha(0.5), ts[0], ts[-1], None, y0, args=system,
                          stepsize_controller=PathSteps(ts, substeps=4), saveat=dfx.SaveAt(ts=ts), max_steps=400)
    out.ys.u                    # [101, 1]; out.ys.counts[-1]: [2400, 400], the Newton steps and the steps

The protocol of the first order (``_system._FirstOrderSystem``, its state, the theta method ``_schemes._Theta``)
stays private until a physics of the first order comes back to the plan. The systems of the library
(``_system._MatrixSystem``, those of ``analysis``) stay private: matrices go through ``transient_analysis`` of a
``model.MatrixModel``.
"""
from dyna_jax.integrators._schemes import CentralDifference, GeneralizedAlpha, PathSteps
from dyna_jax.integrators._system import TERM, SecondOrderState, SecondOrderSystem, StepSolution

__all__ = ["CentralDifference", "GeneralizedAlpha", "PathSteps", "SecondOrderState", "SecondOrderSystem",
           "StepSolution", "TERM"]
