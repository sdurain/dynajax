"""
Convergence in time: generalized-alpha and central differences
==============================================================

.. example-meta::
   :level: intermediate
   :domain: Verification, Transient dynamics
   :runtime: about 35 s

The two schemes of :func:`~dyna_jax.analysis.transient_analysis` checked against their theory: the computed
steps of generalized-alpha equal the recurrence of Chung and Hulbert's amplification matrix to round-off, its
spectral radius and numerical damping follow from that matrix as functions of ``rho_inf``, and on a cantilever
vibrating in its first mode both schemes converge at order 2 in the time step.
"""

# %%
# One degree of freedom: the scheme against its amplification matrix
# -------------------------------------------------------------------
# Generalized-alpha :footcite:`chung1993` advances the state :math:`(u_n, v_n, a_n)` of
# :math:`\ddot u + \omega^2 u = 0` by a linear map, :math:`\mathbf{x}_{n+1} = \mathbf{A}(\Omega)\, \mathbf{x}_n`,
# :math:`\Omega = \omega h`. Its parameters follow from the spectral radius at infinity :math:`\rho_\infty`:
# :math:`\alpha_m = (2\rho_\infty - 1)/(\rho_\infty + 1)`, :math:`\alpha_f = \rho_\infty/(\rho_\infty + 1)`,
# :math:`\gamma = 1/2 - \alpha_m + \alpha_f`, :math:`\beta = (1 - \alpha_m + \alpha_f)^2/4`. Below,
# :math:`\mathbf{A}` is written from the three equations of the scheme with NumPy, independently of DynaJAX.
import time

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg

import dyna_jax as dj

start_time = time.perf_counter()


def amplification(Omega, rho_inf):
    """A of generalized-alpha on u'' + w^2 u = 0, for the state (u, h v, h^2 a)."""
    am = (2 * rho_inf - 1) / (rho_inf + 1)
    af = rho_inf / (rho_inf + 1)
    gamma, beta = 0.5 - am + af, 0.25 * (1 - am + af) ** 2
    w2 = Omega**2
    # u1 - beta a1 = u0 + v0 + (1/2 - beta) a0;  v1 - gamma a1 = v0 + (1 - gamma) a0;
    # (1 - am) a1 + (1 - af) w2 u1 = -am a0 - af w2 u0        (h = 1 in these units)
    left = np.array([[1, 0, -beta], [0, 1, -gamma], [(1 - af) * w2, 0, 1 - am]])
    right = np.array([[1, 1, 0.5 - beta], [0, 1, 1 - gamma], [-af * w2, 0, -am]])
    return np.linalg.solve(left, right)


def damping_and_radius(A):
    """The spectral radius of A, and the damping ratio of its principal complex pair
    (lambda = exp(Omega (-xi +- i))), NaN when that pair is real."""
    lam = np.linalg.eigvals(A)
    pair = lam[np.argmax(lam.imag)]
    xi = -np.log(abs(pair)) / np.angle(pair) if pair.imag > 1e-12 else np.nan
    return np.abs(lam).max(), xi


# %%
# The same oscillator in DynaJAX is a :class:`~dyna_jax.model.MatrixModel` of one unknown, started from
# :math:`u_0 = 1`, :math:`v_0 = 0` (its first acceleration is :math:`-\omega^2 u_0`), over 40 steps. The states
# it returns are compared with :math:`\mathbf{A}^n \mathbf{x}_0`; then :math:`\mathbf{A}` is identified from
# the computed states alone (least squares on :math:`\mathbf{x}_{n+1} = \mathbf{A}\mathbf{x}_n`) and its
# spectral radius compared with that of the theory. For ``rho_inf=1`` the states satisfy :math:`h^2 a = -\Omega^2 u`
# at every step: they span a plane, the least squares leaves out the direction they never take (``rcond``).
omega = 2 * np.pi                                       # rad/s, a period of 1 s
oscillator = dj.model.MatrixModel(np.array([[omega**2]]), np.array([[1.0]]))
rest = {"displacement": np.array([1.0]), "velocity": np.array([0.0])}
rhos = [1.0, 0.8, 0.5, 0.0]
Omegas = [0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1e3]
measured = {}
print(f"{'rho_inf':>7s} {'Omega':>7s} {'states vs A^n x0':>17s} "
      f"{'radius (DynaJAX)':>17s} {'radius (theory)':>16s}")
for rho_inf in rhos:
    settings = dj.analysis.transient_settings(rho_inf=rho_inf)
    measured[rho_inf] = []
    for Omega in Omegas:
        h = Omega / omega
        result = dj.analysis.transient_analysis(
            oscillator, None, {"time": h * np.arange(41)}, rest, settings=settings)
        x = np.stack([np.asarray(result.displacement)[:, 0],
                      h * np.asarray(result.velocity)[:, 0],
                      h**2 * np.asarray(result.acceleration)[:, 0]], axis=1)
        A = amplification(Omega, rho_inf)
        theory = [x[0]]
        for _ in range(40):
            theory.append(A @ theory[-1])
        gap = np.abs(np.array(theory) - x).max() / np.abs(x).max()
        identified = np.linalg.lstsq(x[:-1], x[1:], rcond=1e-12)[0].T
        radius, xi = damping_and_radius(identified)
        measured[rho_inf].append((Omega, radius, xi))
        print(f"{rho_inf:7.1f} {Omega:7.1f} {gap:17.1e} {radius:17.6f} "
              f"{damping_and_radius(A)[0]:16.6f}")
        assert gap < 1e-10                    # the same recurrence, to round-off
        assert abs(radius - damping_and_radius(A)[0]) < 1e-8

# %%
# At infinity the spectral radius of that matrix (the one the steps of DynaJAX reproduce) is ``rho_inf`` itself:
# the modes that the step does not resolve lose :math:`1 - \rho_\infty` of their amplitude per step.
# ``rho_inf=1`` is the trapezoidal rule, without numerical dissipation.
for rho_inf in rhos:
    radius = damping_and_radius(amplification(1e5, rho_inf))[0]
    print(f"rho_inf = {rho_inf}: spectral radius of A at Omega = 1e5: {radius:.5f}")
    assert abs(radius - rho_inf) < 1e-3                 # O(1/Omega) from the limit

# %%
# The numerical damping as a function of the step
# -----------------------------------------------
# The curves are the theory (the eigenvalues of :math:`\mathbf{A}`), the dots the values identified from the
# steps computed by DynaJAX. A mode resolved by the step (:math:`h/T \ll 1`) keeps its amplitude to high order,
# whatever ``rho_inf``; a mode with many periods per step is damped. That is the purpose of ``rho_inf < 1``: the
# high frequencies of a mesh, which are not physical, are filtered while the low ones are integrated accurately.
grid = np.logspace(-2, 3, 300)
fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.8), layout="constrained")
for rho_inf, color in zip(rhos, ("#0d5c7a", "#2a9d8f", "#e9a03b", "#c44e52")):
    curves = np.array([damping_and_radius(amplification(O, rho_inf)) for O in grid])
    dots = np.array(measured[rho_inf])
    left.semilogx(grid / (2 * np.pi), curves[:, 0], color=color,
                  label=f"rho_inf = {rho_inf}")
    left.semilogx(dots[:, 0] / (2 * np.pi), dots[:, 1], "o", color=color, ms=4)
    right.semilogx(grid / (2 * np.pi), 100 * curves[:, 1], color=color,
                   label=f"rho_inf = {rho_inf}")
    right.semilogx(dots[:, 0] / (2 * np.pi), 100 * dots[:, 2], "o", color=color, ms=4)
left.set_xlabel("step over period h / T (-)")
left.set_ylabel("spectral radius (-)")
left.set_title("Spectral radius of generalized-alpha")
right.set_xlim(1e-2, 1.0)
right.set_xlabel("step over period h / T (-)")
right.set_ylabel("numerical damping ratio (%)")
right.set_title("Numerical damping (lines: theory, dots: DynaJAX)")
left.legend(fontsize=8)
plt.show()

# %%
# A structure: the order of accuracy in the step
# ----------------------------------------------
# A steel cantilever of 6 hex8 cells (central differences take linear cells), with its lumped mass for both
# schemes. Started from its first mode :math:`\boldsymbol\phi_1` at rest, its exact motion is
# :math:`\boldsymbol\phi_1 \cos\omega_1 t`, :math:`\omega_1` from the eigenproblem of the same
# :math:`\mathbf{K}` and lumped :math:`\mathbf{M}` (SciPy). The error is the largest gap to it over the first
# period, relative to the largest component of the mode.


def box_mesh(nx, ny, nz, lx, ly, lz):
    """A box of hex8 cells, node (i, j, k) numbered i + (nx+1) (j + (ny+1) k)."""
    x, y, z = (np.linspace(0.0, s, n + 1) for s, n in ((lx, nx), (ly, ny), (lz, nz)))
    nodes = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    nodes = nodes.transpose(2, 1, 0, 3).reshape(-1, 3)
    i, j, k = (a.ravel() for a in np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))

    def n(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    corners = [n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k),
               n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1),
               n(i, j + 1, k + 1)]
    return dj.model.Mesh(nodes, {"hex8": np.stack(corners, axis=1)})


mesh = box_mesh(6, 1, 1, 0.6, 0.1, 0.1)
mesh = mesh.with_sets(node_sets={"root": mesh.nodes_where(lambda x, y, z: x == 0.0)})
E0 = 210e9
setup = dj.model.Setup(mesh)
setup.material("steel", E=E0, nu=0.3, rho=7850.0)
setup.displacement("clamp", nodes="root", x=0.0, y=0.0, z=0.0)
structure = setup.build()
K = np.asarray(structure.stiffness().todense())
M = np.asarray(structure.mass(lumped=True).todense())
eigenvalues, modes = scipy.linalg.eigh(K, M)
omega_1 = np.sqrt(eigenvalues[0])
mode = np.asarray(structure.dofmap.expand(modes[:, 0]))
ratio = np.sqrt(eigenvalues[-1]) / omega_1
print(f"{K.shape[0]} free dofs, f1 = {omega_1 / (2 * np.pi):.2f} Hz, "
      f"omega_max / omega_1 = {ratio:.1f}: the critical step 2 / omega_max is "
      f"{np.pi * ratio:.0f} steps per period of the first mode")

# %%
# To change :math:`\omega_1 h` without compiling a new program, the step :math:`h` and the number of steps stay
# fixed and the Young's modulus changes: :math:`\omega_1` scales as :math:`\sqrt{E}` and the mode shape does not
# change. Each run is also compared with the exact solution of its scheme: :math:`\cos n\theta` with
# :math:`\theta = 2\arctan(\Omega/2)` for the trapezoidal rule (``rho_inf=1``) and
# :math:`\theta = 2\arcsin(\Omega/2)` for central differences, :math:`\mathbf{A}^n\mathbf{x}_0` for
# ``rho_inf=0.5``. Central differences are stable for :math:`\omega_{\max} h < 2`; the stable step of DynaJAX
# is a bound below it (from an estimate of :math:`\omega_{\max}` from above), so their study starts at 600 steps
# per period, where they take one step per instant (asserted).


def study(scheme, rho_inf, periods):
    """Errors of the scheme for N steps per period of the first mode, N in periods."""
    n = max(periods)
    h = 2 * np.pi / omega_1 / n
    keywords = {} if rho_inf is None else {"rho_inf": rho_inf}
    settings = dj.analysis.transient_settings(scheme=scheme, mass="lumped", **keywords)
    t = h * np.arange(n + 1)
    start = {"displacement": mode, "velocity": np.zeros_like(mode)}
    rows = []
    for N in periods:
        w = 2 * np.pi / (N * h)
        result = dj.analysis.transient_analysis(
            structure, {"steel.E": E0 * (w / omega_1) ** 2}, {"time": t}, start,
            settings=settings)
        assert int(np.asarray(result.steps).max()) == 1  # one step per instant
        first = slice(0, N + 1)                          # the first period
        u = np.asarray(result.displacement)[first]
        Omega, steps = w * h, np.arange(N + 1)
        if rho_inf is None:
            q = np.cos(2 * np.arcsin(Omega / 2) * steps)
        elif rho_inf == 1.0:
            q = np.cos(2 * np.arctan(Omega / 2) * steps)
        else:
            A, x = amplification(Omega, rho_inf), [np.array([1.0, 0.0, -Omega**2])]
            for _ in range(N):
                x.append(A @ x[-1])
            q = np.array(x)[:, 0]
        scale = np.abs(mode).max()
        error = np.abs(u - np.cos(w * t[first])[:, None, None] * mode).max() / scale
        discrete = np.abs(u - q[:, None, None] * mode).max() / scale
        assert discrete < 1e-10                          # the scheme's own solution
        rows.append((Omega, error, discrete))
        print(f"{scheme:18s} {str(rho_inf):>7s} {N:5d} {Omega:10.3e} {error:10.3e}")
    return np.array(rows)


print(f"{'scheme':18s} {'rho_inf':>7s} {'N':>5s} {'omega_1 h':>10s} {'error':>10s}")


runs = {"generalized-alpha, rho_inf = 1": study("generalized-alpha", 1.0,
                                                [20, 40, 80, 160, 320]),
        "generalized-alpha, rho_inf = 0.5": study("generalized-alpha", 0.5,
                                                  [20, 40, 80, 160, 320]),
        "central differences": study("central-difference", None,
                                     [600, 1200, 2400, 4800])}

# %%
# The observed orders
# -------------------
# The slope of the error against :math:`\omega_1 h` on a log-log scale, asserted within 0.1 of 2. The gap of each
# run to the exact solution of its scheme (last column) is round-off: DynaJAX computes the schemes as written.
fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
for label, rows in runs.items():
    order = np.polyfit(np.log(rows[:, 0]), np.log(rows[:, 1]), 1)[0]
    print(f"{label}: observed order {order:.3f}; error {rows[-1, 1]:.2e} at "
          f"omega_1 h = {rows[-1, 0]:.2e}; largest gap to its own recurrence "
          f"{rows[:, 2].max():.1e}")
    assert abs(order - 2) < 0.1
    ax.loglog(rows[:, 0], rows[:, 1], "o-", label=f"{label} (order {order:.2f})")
x = np.array([3e-3, 0.3])
ax.loglog(x, 0.4 * x**2, ":", color="0.5", label="slope 2")
ax.set_xlabel("omega_1 h (rad)")
ax.set_ylabel("largest relative error over a period")
ax.set_title("Cantilever in its first mode: error against the step")
ax.legend(fontsize=8)
plt.show()

# %%
# Generalized-alpha keeps its second order at ``rho_inf = 0.5``, with a larger constant (its numerical damping
# at the resolved frequencies). The trapezoidal rule lengthens the period by :math:`\Omega^2/12`, central
# differences shorten it by :math:`\Omega^2/24` :footcite:`hughes2000`: at the same step central differences are
# more accurate, but their step is bounded by the highest frequency of the mesh, whatever the accuracy needed for
# the modes of interest: on a finer mesh that bound falls with the cell size, and the implicit scheme, stable at
# any step, takes steps chosen for the first modes alone.
print(f"run time of this script: {time.perf_counter() - start_time:.0f} s")

# %%
# The tests of the repository check the same schemes in more ways (``tests/test_schemes.py``: generalized-alpha
# against Chung and Hulbert's recurrence on a chain with coupled mass, damping and load to 1e-12, its spectral
# radius within 2e-4 of ``rho_inf`` at :math:`\Omega = 10^6`, the energy of the trapezoidal rule to 1e-10, central
# differences bounded at 0.99 of their critical step and divergent at 1.01). See :doc:`/verification/verification`
# and :doc:`/theory/time_integration`.
#
# .. footbibliography::
