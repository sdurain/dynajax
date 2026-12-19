"""Oracle of the transient analysis with frictional contact in 2D: an elastic block on a rigid ground.

The schemes of the prototype of 26/11 (``~/prototypes/transient_contact_2d``), written by hand
outside the library: the independent reference of the transient analysis of the plan
``docs/plans/2026-11-26-time-integration.md`` (its steps I2, X2 and G compare the library to it; decision
``docs/decisions/2026-11-26-time-integration.md``). Its time loops are ``lax.scan`` and ``lax.while_loop``, its
contact a law per node, its linear algebra dense: nothing of the transient analysis of the library.

* The model (`block`): a block of quad4 cells in plane strain under gravity, built by dyna_jax's ``Setup`` (K, M and
  the gravity load only), its lumped mass the row sums of M (`matrices`), no support: a free body that the ground
  holds through the contact alone.
* The contact (`law`, `contact`): the nodes of the bottom face against the rigid ground y = 0, a penalty
  k = c E / h times the length of face of each node (h at the interior nodes, h / 2 at the two corners), Coulomb's
  friction by a radial return, the tangential stiffness the normal one, the plastic slips of the nodes as state.
* The explicit scheme (`central_difference`): central differences, the lumped mass, the damping beta K on the
  velocity of the half step; `stable_step` is the exact stable step (``eigvalsh``) with every pair closed and stuck.
* The implicit scheme (`generalized_alpha`): Chung and Hulbert's generalized-alpha, the step matrix dense and
  factorized once per run, the contact by Woodbury's identity on the dofs of the bottom face, a Newton to 1e-12. Its
  contact forces are those of the displacement of the alpha point (``interpolated=False``, the prototype), or
  interpolated between the ends of the step, F_{n+1-alpha_f} = (1 - alpha_f) F(u_{n+1}) + alpha_f F_n (``True``,
  the variant of the library).
* ``correction(t, u, v) -> [n]``, an optional force added to the loads (a learned model): evaluated at the start of
  each step, (t_n, u_n, v_n), and held over the step, as the slips of the friction (the rule of the library).

Both schemes are compiled by ``eqx.filter_jit``: the arrays of their arguments are traced (K, m, k, the states, an
array of mu under ``jax.vmap``, the weights of an equinox MLP), the rest is static (the block, hashed by identity, the
Python numbers, the functions): a new Python number compiles again.

The cases of the prototype: `posed` (the block at rest on its contact springs, every pair stuck: the start of the
incline, gravity turned by `ALPHA`), `thrown` (lifted by 1 mm and thrown). Units: mm, N, t, s.

Run it to print the figures of the prototype beside the oracle's (about a minute on the CPU)::

    python oracle/transient_contact_2d.py
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "meshes"))     # the test meshers of dyna_jax
from box import rectangle  # noqa: E402

import dyna_jax as dj  # noqa: E402     (float64: dyna_jax sets jax_enable_x64)

L, H, SIZE = 20.0, 10.0, 1.0        # mm: the block and its cells
E, NU, RHO = 50.0, 0.3, 1.2e-9      # MPa, -, t/mm^3: a polymer
G = 9810.0                          # mm/s^2
PENALTY = 10.0                      # c of k = c E / h (the library's default)
BETA = 2e-6                         # s: the damping C = BETA K
ALPHA = np.deg2rad(20.0)            # the incline: the gravity turned by ALPHA
LIFT, V0 = 1.0, (300.0, -150.0)     # the throw: mm above the ground, mm/s


@dataclass(frozen=True, eq=False)
class Block:
    """The block (host; hashed by identity: a static argument of the compiled schemes): its structure, sizes, the
    size of its cells, coordinates [n_nodes, 2], bottom nodes [p] from left to right and the length of face of each
    [p]."""

    structure: object
    n: int
    n_nodes: int
    size: float
    X: jax.Array
    bottom: np.ndarray
    share: np.ndarray


class Contact(NamedTuple):
    """The contact of the bottom face at a displacement, from the slips of the start of the step."""

    force: jax.Array       # [n] the contact forces on the block, on every dof
    slip: jax.Array        # [p] the plastic slips after the radial return
    status: jax.Array      # [p] 0 open, 1 stuck, 2 sliding
    normal: jax.Array      # [p] the normal forces (>= 0)
    tangent: jax.Array     # [p] the tangential forces
    energy: jax.Array      # () the elastic energy of the penalty springs


class State(NamedTuple):
    """All that a step needs: a run started from a saved state is the rest of the run that saved it."""

    time: jax.Array        # ()
    u: jax.Array           # [n] displacement
    v: jax.Array           # [n] velocity
    a: jax.Array           # [n] acceleration
    pushed: jax.Array      # [n] contact forces and correction of the forces at the end of the step (F_n)
    correction: jax.Array  # [n] the correction for the next step, at (t_n, u_n, v_n)
    slip: jax.Array        # [p] plastic slips
    friction: jax.Array    # () energy dissipated by friction
    damping: jax.Array     # () energy dissipated by the damping


def block(nx: int = 20, ny: int = 10, length: float = L, height: float = H) -> Block:
    """The block of ``nx`` x ``ny`` quad4 cells, of the polymer ``"polymer"`` (`E`, `NU`, `RHO`), in plane strain,
    under the gravity ``"weight"`` (x 0, y -`G`): its values are named ``"polymer.E"``, ``"weight.x"``..."""
    mesh = rectangle(nx, ny, length, height)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=E, nu=NU, rho=RHO)
    setup.elements("block", formulation="plane_strain")
    setup.gravity("weight", x=0.0, y=-G)
    structure = setup.build()
    bottom = np.asarray(mesh.node_sets["y0"])
    bottom = bottom[np.argsort(mesh.nodes[bottom, 0])]
    size = length / nx
    share = np.full(bottom.size, size)
    share[[0, -1]] = size / 2
    return Block(structure, 2 * mesh.n_nodes, mesh.n_nodes, size, jnp.asarray(mesh.nodes[:, :2]), bottom, share)


def matrices(blk: Block, values=None):
    """K (sparse) and the lumped mass m [n] (the row sums of M) at the named ``values``."""
    K, M = blk.structure.stiffness(values), blk.structure.mass(values)
    return K, M @ jnp.ones(blk.n)


def stiffness(blk: Block, young=E, penalty=PENALTY):
    """The penalty k [p] of the bottom nodes, normal and tangential: c E / h times their length of face."""
    return penalty * young / blk.size * jnp.asarray(blk.share)


def law(U, slip, mu, k, y):
    """The forces (tangential, normal) on one node of displacement U = (u_x, u_y), plastic slip ``slip`` and height
    ``y``; aux: its status (0 open, 1 stuck, 2 sliding)."""
    gap = y + U[1]
    closed = gap < 0.0
    normal = jnp.where(closed, -k * gap, 0.0)
    trial = -k * (U[0] - slip)                  # stuck: the elastic slip u_x - s
    sliding = closed & (jnp.abs(trial) > mu * normal)
    tangent = jnp.where(sliding, mu * normal * jnp.sign(trial), trial)
    tangent = jnp.where(closed, tangent, 0.0)
    return jnp.stack([tangent, normal]), jnp.where(closed, jnp.where(sliding, 2, 1), 0)


_NODES = jax.vmap(law, in_axes=(0, 0, None, 0, 0))
_JACOBIAN = jax.vmap(jax.jacfwd(law, has_aux=True), in_axes=(0, 0, None, 0, 0))


def contact(blk: Block, u, slip, mu, k) -> Contact:
    """The contact of the bottom face at the displacement u [n], from the slips of the start of the step."""
    U = u.reshape(blk.n_nodes, 2)[blk.bottom]
    forces, status = _NODES(U, slip, mu, k, blk.X[blk.bottom, 1])
    tangent, normal = forces[:, 0], forces[:, 1]
    slip = jnp.where(status > 0, U[:, 0] + tangent / k, U[:, 0])
    gap = blk.X[blk.bottom, 1] + U[:, 1]
    springs = 0.5 * k * gap**2 + 0.5 * tangent**2 / k
    energy = jnp.sum(jnp.where(status > 0, springs, 0.0))
    force = jnp.zeros((blk.n_nodes, 2)).at[blk.bottom].set(forces).reshape(-1)
    return Contact(force, slip, status, normal, tangent, energy)


def _loading(f) -> Callable:
    return f if callable(f) else (lambda t: f)


def _corrected(correction, t, u, v):
    return jnp.zeros_like(u) if correction is None else correction(t, u, v)


def start(blk: Block, K, m, k, u0, v0, f, mu, beta, *, t0=0.0, slip=None, correction=None) -> State:
    """The state at t0 from u0 and v0 [n] and the plastic slips ``slip`` [p], a0 = M^-1 (forces at t0).

    ``slip=None``: zero, the anchors of the friction at the declared positions of the nodes, which is the rest of
    `posed` (its springs are anchored there) and of a block in flight; a u0 displaced along x with closed pairs
    anchored at u0 takes ``slip=u0.reshape(-1, 2)[blk.bottom, 0]``."""
    slip = jnp.zeros(blk.bottom.size) if slip is None else jnp.asarray(slip, jnp.float64)
    t0 = jnp.asarray(t0, jnp.float64)
    extra = _corrected(correction, t0, u0, v0)
    pushed = contact(blk, u0, slip, mu, k).force + extra
    a0 = (_loading(f)(t0) - K @ u0 - beta * (K @ v0) + pushed) / m
    return State(t0, u0, v0, a0, pushed, extra, slip, jnp.zeros(()), jnp.zeros(()))


@eqx.filter_jit
def central_difference(blk: Block, K, m, k, state: State, f, mu, beta, dt, *, n_out: int, every: int,
                       correction=None):
    """``n_out`` saved states, ``every`` steps apart, and the contact at each: central differences,

        v_{n+1/2} = v_n + dt/2 a_n,  u_{n+1} = u_n + dt v_{n+1/2},
        a_{n+1} = (f - K u_{n+1} - beta K v_{n+1/2} + f_c(u_{n+1}, s_n) + correction_n) / m,
        v_{n+1} = v_{n+1/2} + dt/2 a_{n+1},

    the slips updated by the radial return at each step, the energy dissipated by friction and by the damping
    accumulated. ``f`` is the load [n] or a function of time; ``correction(t, u, v)`` [n] too (None: none), that of
    the start of the step."""
    load = _loading(f)

    def step(s, _):
        t = s.time + dt
        v_half = s.v + 0.5 * dt * s.a
        u = s.u + dt * v_half
        damp = beta * (K @ v_half)
        c = contact(blk, u, s.slip, mu, k)
        pushed = c.force + s.correction
        a = (load(t) - K @ u - damp + pushed) / m
        v = v_half + 0.5 * dt * a
        rubbed = jnp.sum(jnp.abs(c.tangent * (c.slip - s.slip)))
        dissipated = s.damping + dt * v_half @ damp
        extra = _corrected(correction, t, u, v)
        return State(t, u, v, a, pushed, extra, c.slip, s.friction + rubbed, dissipated), None

    def saved(s, _):
        s, _ = jax.lax.scan(step, s, None, length=every)
        return s, (s, contact(blk, s.u, s.slip, mu, k))

    return jax.lax.scan(saved, state, None, length=n_out)[1]


def coefficients(rho_inf):
    """(alpha_m, alpha_f, gamma, beta) of generalized-alpha for the spectral radius ``rho_inf`` (Chung, Hulbert)."""
    a_m = (2 * rho_inf - 1) / (rho_inf + 1)
    a_f = rho_inf / (rho_inf + 1)
    gamma = 0.5 - a_m + a_f
    return a_m, a_f, gamma, 0.25 * (1 - a_m + a_f) ** 2


@eqx.filter_jit
def generalized_alpha(blk: Block, K, m, k, state: State, f, mu, beta, dt, rho_inf, *, n_steps: int,
                      interpolated: bool = False, tol: float = 1e-12, max_iter: int = 30, correction=None):
    """``n_steps`` steps of generalized-alpha from ``state``: ``(final state, (states, contacts, iterations,
    converged))``, the state, the contact (at u_{n+1}, from the slips of the start of the step), the Newton steps and
    whether the Newton met ``tol`` of every step (an unconverged step is kept: the chattering cases of the prototype
    reach ``max_iter``; a reference takes the steps that converged).

    The residual of a step, at the alpha points (a the Newmark acceleration of u = u_{n+1}),

        m a_{n+1-alpha_m} + K u_{n+1-alpha_f} + beta K v_{n+1-alpha_f} - f(t_{n+1-alpha_f}) - f_c

    with f_c the contact force at u_{n+1-alpha_f} plus the correction of the start of the step
    (``interpolated=False``, the prototype), or (1 - alpha_f) (f_c(u_{n+1}) + correction_n) + alpha_f F_n, F_n those
    of the end of the previous step (``True``). Newton from u_n + dt v_n + dt^2/2 a_n, its step by the factorization
    of the dense step matrix (once per run) and Woodbury's identity on the 2 p dofs of the bottom face (their 2 x 2
    contact tangents), until the step is below ``tol`` times max|u| + 1e-6 (at most ``max_iter``); the slips
    updated at u_{n+1}. The energy dissipated by the damping is the work of beta K v_{n+1-alpha_f} along u_{n+1} -
    u_n (the damping force of the step equation), so that `energies` closes on the numerical dissipation of the
    scheme alone."""
    load = _loading(f)
    a_m, a_f, gamma, b = coefficients(rho_inf)
    c_u = 1 - a_f
    stiff = K.todense()
    n_nodes, bottom = blk.n_nodes, blk.bottom
    lu = jsl.lu_factor(jnp.diag(m * (1 - a_m) / (b * dt**2)) + stiff * c_u * (1 + beta * gamma / (b * dt)))
    P = jnp.asarray(np.stack([2 * bottom, 2 * bottom + 1], 1).reshape(-1))
    Z = jsl.lu_solve(lu, jnp.eye(blk.n)[:, P])           # the step matrix^-1 on the contact dofs
    S = Z[P]
    heights = blk.X[bottom, 1]

    def step(s, _):
        t = s.time + dt
        t_a = c_u * t + a_f * s.time

        def kinematics(u):
            a = (u - s.u - dt * s.v) / (b * dt**2) - (1 / (2 * b) - 1) * s.a
            return a, s.v + dt * ((1 - gamma) * s.a + gamma * a)

        def residual(u):
            a, v = kinematics(u)
            u_a, v_a = c_u * u + a_f * s.u, c_u * v + a_f * s.v
            a_a = (1 - a_m) * a + a_m * s.a
            if interpolated:
                pushed = c_u * (contact(blk, u, s.slip, mu, k).force + s.correction) + a_f * s.pushed
                f_a = c_u * load(t) + a_f * load(s.time)
            else:
                pushed = contact(blk, u_a, s.slip, mu, k).force + s.correction
                f_a = load(t_a)
            return m * a_a + K @ u_a + beta * (K @ v_a) - f_a - pushed

        def newton(carry):
            u, i, _ = carry
            r = residual(u)
            at = u if interpolated else c_u * u + a_f * s.u
            U = at.reshape(n_nodes, 2)[bottom]
            J = c_u * _JACOBIAN(U, s.slip, mu, k, heights)[0]     # [p, 2, 2]
            B = jsl.block_diag(*J)
            y = jsl.lu_solve(lu, -r)
            w = jnp.linalg.solve(jnp.eye(P.size) - B @ S, B @ y[P])
            du = y + Z @ w
            return u + du, i + 1, jnp.max(jnp.abs(du))

        def going(carry):
            u, i, change = carry
            return (i < max_iter) & (change > tol * (jnp.max(jnp.abs(u)) + 1e-6))

        guess = s.u + dt * s.v + 0.5 * dt**2 * s.a
        u, iterations, change = jax.lax.while_loop(going, newton, (guess, 0, jnp.inf))
        converged = change <= tol * (jnp.max(jnp.abs(u)) + 1e-6)
        a, v = kinematics(u)
        c = contact(blk, u, s.slip, mu, k)
        rubbed = jnp.sum(jnp.abs(c.tangent * (c.slip - s.slip)))
        damped = (u - s.u) @ (beta * (K @ (c_u * v + a_f * s.v)))
        new = State(t, u, v, a, c.force + s.correction, _corrected(correction, t, u, v), c.slip,
                    s.friction + rubbed, s.damping + damped)
        return new, (new, c, iterations, converged)

    return jax.lax.scan(step, state, None, length=n_steps)


def springs(blk: Block, k) -> np.ndarray:
    """The diagonal [n] of the contact stiffness with every pair closed and stuck (host)."""
    out = np.zeros(blk.n)
    out[2 * blk.bottom] = out[2 * blk.bottom + 1] = np.asarray(k)
    return out


def stable_step(blk: Block, K, m, k, beta):
    """The exact stable step of `central_difference` (host): ``(dt, (omega_free, omega_max))``, dt = 2 / omega_max
    (sqrt(1 + xi^2) - xi), omega_max the highest frequency of the lumped model with every pair closed and stuck,
    xi = beta omega_max / 2; omega_free without the contact springs."""
    scale = 1.0 / np.sqrt(np.asarray(m))
    stiff = np.asarray(K.todense())
    omega = [np.sqrt(np.linalg.eigvalsh(scale[:, None] * A * scale[None, :]).max())
             for A in (stiff, stiff + np.diag(springs(blk, k)))]
    xi = beta * omega[1] / 2
    return 2.0 / omega[1] * (np.sqrt(1.0 + xi**2) - xi), tuple(omega)


def tilted(alpha=ALPHA) -> dict:
    """The values of the gravity turned by ``alpha``: the ground stays horizontal, the incline is in the load."""
    return {"weight.x": G * np.sin(alpha), "weight.y": -G * np.cos(alpha)}


def posed(blk: Block, K, k, f):
    """The block at rest on its contact springs under the load f [n], every pair closed and stuck (host solve)."""
    return jnp.asarray(np.linalg.solve(np.asarray(K.todense()) + np.diag(springs(blk, k)), np.asarray(f)))


def thrown(blk: Block, lift=LIFT, velocity=V0):
    """u0 and v0 [n] of the throw: every node lifted by ``lift``, thrown at ``velocity``."""
    u0 = jnp.zeros((blk.n_nodes, 2)).at[:, 1].set(lift).reshape(-1)
    return u0, jnp.tile(jnp.asarray(velocity, jnp.float64), blk.n_nodes)


def energies(K, m, s: State, c: Contact, f) -> dict:
    """Kinetic, strain, contact springs, potential of a constant load f and the dissipated energies: their sum is
    constant to the accuracy of central differences (1e-8 N mm on the damped incline), and decreases by the numerical
    dissipation of generalized-alpha."""
    return {"kinetic": 0.5 * jnp.sum(m * s.v**2), "strain": 0.5 * s.u @ (K @ s.u), "contact": c.energy,
            "gravity": -f @ s.u, "friction": s.friction, "damping": s.damping}


def centre(m, field, axis: int):
    """The mass-weighted mean of a nodal field [..., n] along x (0) or y (1) (host)."""
    m = np.asarray(m)
    return np.asarray((np.asarray(field)[..., axis::2] * m[axis::2]).sum(-1) / m[axis::2].sum())


def _figures():
    """The figures of the prototype, printed beside the oracle's."""
    import time

    blk = block()
    K, m = matrices(blk)
    k = stiffness(blk)
    mass = float(m[0::2].sum())
    limit, (omega_free, omega_max) = stable_step(blk, K, m, k, BETA)
    dt = 0.9 * limit
    print(f"mass {mass:.4e} t (prototype 2.4000e-07); omega_max {omega_free:.3e} / {omega_max:.3e} rad/s "
          f"(4.781e+05 / 1.002e+06); stable step {limit:.3e} s (8.249e-07)")

    incline = blk.structure.load(tilted())
    u_rest = posed(blk, K, k, incline)
    mus = jnp.array([0.2, 0.3, 0.5])
    n_out = int(np.ceil(0.04 / (dt * 400)))
    tic = time.perf_counter()
    history, contacts = jax.vmap(lambda mu: central_difference(
        blk, K, m, k, start(blk, K, m, k, u_rest, jnp.zeros(blk.n), incline, mu, BETA), incline, mu, BETA, dt,
        n_out=n_out, every=400))(mus)
    times = dt * 400 * np.arange(1, n_out + 1)
    x0 = float(centre(m, u_rest, 0))
    x_c = centre(m, history.u, 0)
    for i, (mu, printed) in enumerate(zip(np.asarray(mus), ("+4.9e-06", "+4.6e-04", "+1.5e-08"))):
        accel = max(G * (np.sin(ALPHA) - mu * np.cos(ALPHA)), 0.0)
        theory = 0.5 * accel * times[-1] ** 2
        error = (x_c[i, -1] - x0 - theory) / max(theory, 1e-12)
        print(f"incline, explicit, mu = {mu}: relative error {error:+.1e} (prototype {printed})")
    print(f"  ({n_out * 400} steps x 3 cases in {time.perf_counter() - tic:.1f} s)")

    gravity = blk.structure.load()
    u0, v0 = thrown(blk)
    n_out = int(np.ceil(0.15 / (dt * 250)))
    throw, touches = central_difference(blk, K, m, k, start(blk, K, m, k, u0, v0, gravity, 0.3, BETA), gravity,
                                        0.3, BETA, dt, n_out=n_out, every=250)
    times = dt * 250 * np.arange(1, n_out + 1)
    y_c, v_x, v_y = centre(m, throw.u, 1), centre(m, throw.v, 0), centre(m, throw.v, 1)
    landing = (V0[1] + np.sqrt(V0[1] ** 2 + 2 * G * LIFT)) / G
    flight = times < landing - dt * 250
    parabola = LIFT + V0[1] * times - 0.5 * G * times**2
    fast = v_x > 30.0
    impulses = v_x - V0[0] + 0.3 * (G * times + v_y - V0[1])
    parts = jax.vmap(energies, in_axes=(None, None, 0, 0, None))(K, m, throw, touches, gravity)
    first = 0.5 * float(jnp.sum(m * v0**2)) - float(gravity @ u0)
    drift = np.abs(np.asarray(sum(parts.values())) - first).max()
    print(f"throw: flight {np.abs(y_c - parabola)[flight].max():.1e} mm (1.3e-11), impulses "
          f"{np.abs(impulses[fast]).max():.1e} mm/s (1.6e-06), stop at {1e3 * times[np.argmax(v_x < 0.5)]:.1f} ms "
          f"(117.1), the balance {drift / first:.1e} of the energy (1.1e-03)")

    for beta, printed in ((0.0, "1.4e-03 of 1.4e-03; without damping the motion is chaotic: its digits change "
                                "with the last bits"), (BETA, "1.4e-08 of 4.4e-04")):
        step = 0.9 * stable_step(blk, K, m, k, beta)[0]
        n_out = int(np.ceil(0.04 / (step * 200)))
        s0 = start(blk, K, m, k, u_rest, jnp.zeros(blk.n), incline, 0.2, beta)
        run, touch = central_difference(blk, K, m, k, s0, incline, 0.2, beta, step, n_out=n_out, every=200)
        parts = jax.vmap(energies, in_axes=(None, None, 0, 0, None))(K, m, run, touch, incline)
        rest = contact(blk, u_rest, jnp.zeros(blk.bottom.size), 0.2, k)
        drift = np.abs(np.asarray(sum(parts.values()) - sum(energies(K, m, s0, rest, incline).values()))).max()
        print(f"incline, explicit, mu = 0.2, beta {beta:.0e}: the balance moves by {drift:.1e} N mm of a kinetic "
              f"energy of {float(parts['kinetic'].max()):.1e} (prototype {printed})")

    accel = G * (np.sin(ALPHA) - 0.3 * np.cos(ALPHA))
    weight = mass * G * np.cos(ALPHA)
    theory = 0.5 * accel * 0.04**2
    prototype = {2e-5: ("+1.6e-04", "+1.6e-04", "+1.7e-04"), 1e-4: ("+3.1e-01", "+6.7e-02", "+1.0e-04"),
                 4e-4: ("-1.9e-06", "+1.4e-04", "+4.0e-04")}
    for interpolated in (False, True):
        for step, printed in prototype.items():
            s0 = start(blk, K, m, k, u_rest, jnp.zeros(blk.n), incline, 0.3, BETA)
            _, (states, touched, iterations, _) = jax.vmap(lambda rho: generalized_alpha(
                blk, K, m, k, s0, incline, 0.3, BETA, step, rho, n_steps=int(round(0.04 / step)),
                interpolated=interpolated))(jnp.array([1.0, 0.8, 0.5]))
            x_c = centre(m, states.u, 0)
            normal = np.asarray(touched.normal).sum(-1) / weight
            for i, rho in enumerate((1.0, 0.8, 0.5)):
                kind = "forces interpolated" if interpolated else f"the prototype {printed[i]}"
                print(f"incline, implicit, dt {step:.0e} ({step / dt:.0f} x), rho_inf {rho}: relative error "
                      f"{(x_c[i, -1] - x0 - theory) / theory:+.1e} ({kind}), N / weight in "
                      f"[{normal[i].min():.2f}, {normal[i].max():.1f}], Newton {float(iterations[i].mean()):.2f}"
                      f" (at most {int(iterations[i].max())})")


if __name__ == "__main__":
    if not jax.config.jax_platforms:
        jax.config.update("jax_platforms", "cpu")        # the GPU is shared: JAX_PLATFORMS=cuda,cpu to use it
    _figures()
