<!-- Written by tools/site/examples.py from examples/usecase/CEA_homotopique.ipynb (run 6b1d53db3094c9aa): edit the notebook. -->
# Complex eigenvalue analysis of the brake of Sadet et al.: FOM, ROM and ROM + homotopy

{repo}`Notebook on GitHub <examples/usecase/CEA_homotopique.ipynb>` · {download}`Download it <../../../examples/usecase/CEA_homotopique.ipynb>` · {repo}`sadet_brake_coarse.msh <examples/geom_usecase/sadet_brake_coarse.msh>`

The coarse brake of Sadet et al. (MSSP 153, 2021): a cast-iron disc, two pads (a steel back
plate and an orthotropic sintered lining), 25 bar on the pad backs, the disc turning at
8.17 rad/s. The mesh is `../geom_usecase/sadet_brake_coarse.msh` (gmsh); its node group
`GROUND`, the nodes of the pad backs, carries a soft spring each to hold the pads along z.

The complex eigenvalue analysis (CEA) is swept over 21 friction coefficients with three
models: the full model (FOM, Arnoldi on the full tangent), and the tangent projected on two
bases built once at the friction of the paper (mu = 0.6): the real modes of the system
without friction (ROM), and these modes with the perturbed vectors of the homotopy, order 3
(ROM + homotopy). The branches are then tracked by MAC and compared.

```{code-block} python

import os
os.sched_setaffinity(0, range(1, os.cpu_count(), 2))  # one socket, before jax
os.environ.pop("JAX_PLATFORMS", None)                  # JAX chooses the best device
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import logging
import time
import jax
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
import dyna_jax as dj
logging.basicConfig(level=logging.INFO)
CPU = jax.devices("cpu")[0]
GPU = next((d for d in jax.devices() if d.platform == "gpu"), CPU)
jax.config.update("jax_default_device", CPU)    # full model on the CPU (PARDISO)

MESH = "../geom_usecase/sadet_brake_coarse.msh"
MU_REF = 0.6                # the friction of the paper, where the bases are built
OMEGA = 8.17                # the disc about z (rad/s)
ALPHA, BETA = 25.0, 5e-8    # Rayleigh's damping of the paper, table 2 (1/s, s)
PRESSURE = 25e5             # on the back plates (Pa): 25 bar
K_GROUND = 0.25879          # each spring to the ground (N/m): a pad (0.472 kg) at 1 Hz
MUS = np.linspace(0.0, 0.8, 21)   # the frictions of the sweep
F_MAX = 20e3                # the band of the paper (Hz)
```

## The model

One declaration per line on the named groups of the mesh: three materials, the supports, the
pressure, and a contact with friction between each pad and its face of the disc.

* **The contact** is enforced by Lagrange multipliers: no penetration, no penalty stiffness to
  tune.
* **The rotation** is in the contact (`drive="rotation"`): the mesh does not turn, the disc
  slides under the pads at $\omega \times r$, which gives each friction force its direction.
* **The springs to the ground**, 0.26 N/m a node, only remove the rigid motion of the pads
  along z: a pad alone on them would oscillate at 1 Hz, far below the band studied.

```{code-block} python

deck = dj.exchange.read_deck(MESH, units="m")
mesh = dj.model.Mesh.from_deck(deck)
ground = mesh.node_sets["GROUND"]                       # the nodes of the pad backs
mesh = mesh.with_cells("spring1", ground[:, None], element_set="GROUND")
model = dj.model.Setup(mesh)
# the materials, with the Rayleigh damping of the paper (table 2) on each part
model.material("disc", E=130e9, nu=0.3, rho=7200.0,                  # disc, cast iron
               damping_mass=ALPHA, damping_stiffness=BETA)
model.material("plate", E=170e9, nu=0.3, rho=7300.0,                 # plates, steel
               damping_mass=ALPHA, damping_stiffness=BETA)
model.material("lining", law="orthotropic_elastic", rho=2600.0,      # linings, sinter
               Ex=6.5e9, Ey=6.5e9, Ez=3.5e9, nu_xy=0.15, nu_yz=0.2, nu_xz=0.2,
               G_xy=6.5e9 / 2.3, G_yz=1e9, G_xz=1e9,
               damping_mass=ALPHA, damping_stiffness=BETA)
model.assign("disc", cells="DISC")
model.assign("plate", cells="PLATE")
model.assign("lining", cells="LINING")
model.elements("ground", cells="GROUND", formulation="spring", z=K_GROUND)
model.displacement("hub", nodes="HUB", x=0.0, y=0.0, z=0.0)          # clamped hub
model.displacement("guide", nodes="GUIDE", x=0.0, y=0.0)             # in the caliper
model.pressure("press", facets="BACK", p=PRESSURE)                   # on the backs
for side in ("IN", "OUT"):
    model.contact(f"rub_{side.lower()}", slave=f"CONTACT_{side}",
                  master=f"TARGET_{side}", friction=MU_REF, method="lagrange",
                  drive="rotation", omega=OMEGA, axis="z")
structure = model.build()
print(f"{structure.dofmap.n_free} free dofs, "
      f"{structure.contact_nodes.size} contact pairs")
```

```{code-block} text
:class: dj-output

3240 free dofs, 144 contact pairs
```

```{code-block} python

scene = dj.view.scene(structure)        # the model alone, without a result
dj.view.show(scene)                      # colored by material: disc, plate, lining
```

```{image} images/CEA_homotopique_01.png
:alt: Complex eigenvalue analysis of the brake of Sadet et al.: FOM, ROM and ROM + homotopy, figure 1
```

## The sliding equilibrium

The pads are pressed, the disc slides: `static_analysis` solves the contact and the friction
together. The first picture is the norm of the force on each contact node; the friction drags
the pads, so it is not symmetric between the leading and the trailing edge. Everything below
is linearized about this state. (In a notebook, `backend="html"` gives a view to turn and
zoom.)

```{code-block} python

res = dj.analysis.static_analysis(structure)
scene = dj.view.scene(structure, res)
dj.view.show(scene, field="contact_force", on=["CONTACT_IN", "CONTACT_OUT"], warp=None,
             backend="html")             # the norm of the contact force
dj.view.show(scene, field="displacement", warp=None, backend="html")
```

::::{div} dj-figures
```{image} images/CEA_homotopique_02.png
:alt: Complex eigenvalue analysis of the brake of Sadet et al.: FOM, ROM and ROM + homotopy, figure 2
```
```{image} images/CEA_homotopique_03.png
:alt: Complex eigenvalue analysis of the brake of Sadet et al.: FOM, ROM and ROM + homotopy, figure 3
```
::::

## The real modes, without friction

The tangent of the equilibrium without its friction terms is symmetric: its modes are real and
orthogonal. They are the natural basis of a reduced model, and the starting point of the
homotopy. The `cache=` file keeps them from one run to the next.

```{code-block} python

bonded = dj.analysis.linearize(structure, res, friction=False)  # without friction
real = dj.analysis.modal_analysis(bonded.stiffness, bonded.mass, 120,
                                  cache="results/sadet_real.npz")
N = int(np.sum(np.asarray(real.frequencies) < F_MAX))       # real modes below 20 kHz
print(f"N = {N} real modes below {F_MAX / 1e3:g} kHz, at mu = {MU_REF}")
```

```{code-block} text
:class: dj-output

N = 52 real modes below 20 kHz, at mu = 0.6
```

## The sweep over the friction

The projection bases are built ONCE at `MU_REF` (from `res`, `bonded`, `real` and `N` above):

* ROM: the 2N first real modes of the system without friction;
* ROM + homotopy: these 2N real modes and the perturbed vectors of the homotopy, order 3;

then reused at each friction: the tangent of the full model projected on them
(`linearize(..., basis=V)`), solved by the dense method.

With friction, the stiffness is no longer symmetric, and the eigenvalues
$\lambda = \sigma + i\omega$ of

$$\left(\lambda^2 \mathbf M + \lambda \mathbf C + \mathbf K(\mu)\right) \boldsymbol\phi = 0$$

are complex. A mode of $\sigma > 0$ grows: it is a candidate for squeal. The homotopy writes
the passage from the system without friction to the system with friction as a series, and adds
the terms of this series to the basis: the vectors that the friction creates, which no real
mode holds.

::::{dropdown} The code of this step (74 lines)
```{code-block} python

METHODS = ("FOM", "ROM", "ROM + homotopy")
basis_seconds = {"FOM": 0.0}                 # the time to build each basis (once)
start = time.perf_counter()
V = {"ROM": bonded.free_dofs(real.modes[:, :2 * N])}   # the real modes computed above
basis_seconds["ROM"] = time.perf_counter() - start
start = time.perf_counter()
system = dj.analysis.linearize(structure, res)   # the tangent at MU_REF, with friction
T = dj.reduction.homotopy_basis(system.stiffness, system.mass, N, C=system.damping,
                                nominal=(bonded.stiffness, bonded.mass), order=3,
                                real_modes=2 * N)
V["ROM + homotopy"] = system.free_dofs(T)
basis_seconds["ROM + homotopy"] = time.perf_counter() - start
for name in V:
    print(f"{name}: {V[name].shape[1]} vectors "
          f"({V[name].shape[1] / structure.dofmap.n_free:.0%} of the dofs), "
          f"built in {basis_seconds[name]:.1f} s")

ARNOLDI = dj.analysis.modal_settings(symmetric=False)
DENSE = dj.analysis.modal_settings(method="dense", symmetric=False)


def friction(mu):
    return {"rub_in.friction": mu, "rub_out.friction": mu}


@jax.jit
def equilibrium(structure, mu):
    return dj.analysis.static_analysis(structure, friction(mu))


@jax.jit
def full(structure, static):             # FOM: Arnoldi on the full tangent
    system = dj.analysis.linearize(structure, static)
    modes = dj.analysis.modal_analysis(system.stiffness, system.mass, N + 6,
                                       C=system.damping, settings=ARNOLDI)
    return modes.eigenvalues, system.free_dofs(modes.modes)


@jax.jit
def reduced(structure, static, V):       # ROM: the tangent projected on V, dense
    small = dj.analysis.linearize(structure, static, basis=V)
    modes = dj.analysis.modal_analysis(small.stiffness, small.mass, N + 6,
                                       C=small.damping, settings=DENSE)
    return modes.eigenvalues, small.free_dofs(modes.modes)


steps = {"FOM": lambda static: full(structure, static),
         "ROM": lambda static: reduced(structure, static, V["ROM"]),
         "ROM + homotopy": lambda static: reduced(structure, static,
                                                  V["ROM + homotopy"])}
warm = equilibrium(structure, MU_REF)    # compiles each step once: not counted
for step in steps.values():
    jax.block_until_ready(step(warm))

lam = {name: [] for name in METHODS}     # eigenvalues, [n_mu, N]
phi = {name: [] for name in METHODS}     # complex modes, free dofs, [n_mu, n_dofs, N]
seconds = {name: 0.0 for name in METHODS}   # linearize + modal_analysis, over the sweep
for mu in MUS:
    res_mu = equilibrium(structure, mu)
    for name, step in steps.items():
        start = time.perf_counter()
        values, modes = jax.block_until_ready(step(res_mu))
        seconds[name] += time.perf_counter() - start
        keep = np.argsort(np.asarray(values).imag)[:N]   # the N lowest in frequency
        lam[name].append(np.asarray(values)[keep])
        phi[name].append(np.asarray(modes)[:, keep])
    print(f"mu = {mu:.2f}: " + ", ".join(
        f"{n} {int(np.sum(lam[n][-1].real > 0))} unstable" for n in METHODS))
lam = {name: np.array(v) for name, v in lam.items()}
phi = {name: np.array(v) for name, v in phi.items()}
print("per friction: "
      + ", ".join(f"{n} {seconds[n] / MUS.size:.2f} s" for n in METHODS)
      + "; bases once: " + ", ".join(f"{n} {basis_seconds[n]:.1f} s"
                                      for n in ("ROM", "ROM + homotopy")))
```
::::

```{code-block} text
:class: dj-output

ROM: 104 vectors (3% of the dofs), built in 0.7 s
ROM + homotopy: 653 vectors (20% of the dofs), built in 3.2 s
mu = 0.00: FOM 0 unstable, ROM 0 unstable, ROM + homotopy 0 unstable
mu = 0.04: FOM 1 unstable, ROM 1 unstable, ROM + homotopy 1 unstable
mu = 0.08: FOM 2 unstable, ROM 2 unstable, ROM + homotopy 2 unstable
mu = 0.12: FOM 2 unstable, ROM 2 unstable, ROM + homotopy 2 unstable
mu = 0.16: FOM 2 unstable, ROM 2 unstable, ROM + homotopy 2 unstable
mu = 0.20: FOM 3 unstable, ROM 3 unstable, ROM + homotopy 3 unstable
mu = 0.24: FOM 3 unstable, ROM 3 unstable, ROM + homotopy 3 unstable
mu = 0.28: FOM 3 unstable, ROM 3 unstable, ROM + homotopy 3 unstable
mu = 0.32: FOM 4 unstable, ROM 4 unstable, ROM + homotopy 4 unstable
mu = 0.36: FOM 4 unstable, ROM 4 unstable, ROM + homotopy 4 unstable
mu = 0.40: FOM 4 unstable, ROM 4 unstable, ROM + homotopy 4 unstable
mu = 0.44: FOM 4 unstable, ROM 4 unstable, ROM + homotopy 4 unstable
mu = 0.48: FOM 5 unstable, ROM 5 unstable, ROM + homotopy 5 unstable
mu = 0.52: FOM 6 unstable, ROM 5 unstable, ROM + homotopy 6 unstable
mu = 0.56: FOM 6 unstable, ROM 6 unstable, ROM + homotopy 6 unstable
mu = 0.60: FOM 6 unstable, ROM 6 unstable, ROM + homotopy 6 unstable
mu = 0.64: FOM 6 unstable, ROM 6 unstable, ROM + homotopy 6 unstable
mu = 0.68: FOM 6 unstable, ROM 6 unstable, ROM + homotopy 6 unstable
mu = 0.72: FOM 6 unstable, ROM 6 unstable, ROM + homotopy 6 unstable
mu = 0.76: FOM 6 unstable, ROM 6 unstable, ROM + homotopy 6 unstable
mu = 0.80: FOM 6 unstable, ROM 6 unstable, ROM + homotopy 6 unstable
per friction: FOM 4.32 s, ROM 0.13 s, ROM + homotopy 2.65 s; bases once: ROM 0.7 s, ROM + homotopy 3.2 s
```

## The branches tracked by MAC

1. The modes of the FOM tracked by sequential MAC: the modes of friction j + 1 matched to those
   of friction j (Hungarian assignment of scipy on 1 - MAC, the eigenvalue extrapolated from
   j - 1 and j breaking the ties between modes of close MAC, the doublets of the disc).
2. ROM and ROM + homotopy matched to the tracked FOM at each friction, so that the three
   curves of a branch are the same mode.
3. The branches where a method departs from the FOM, and the pair that coalesces where they
   depart the most.

::::{dropdown} The code of this step (94 lines)
```{code-block} python

D_SIGMA = 50.0   # a branch is shown if a reduced model departs from the FOM by 50 1/s
D_FREQ = 5e-3    # on sigma, or by 0.5 % in frequency, at one friction at least
W_LAMBDA = 10.0  # the weight of the continuity of lambda between modes of close MAC
COLORS = {"FOM": "#2a78d6", "ROM": "#3a9e5c", "ROM + homotopy": "#eb6834"}
LINES = {"FOM": dict(ls="-", lw=2.0),
         "ROM": dict(ls="--", lw=1.0, marker="x", ms=5),
         "ROM + homotopy": dict(ls=":", lw=1.2, marker="o", ms=7, mfc="none")}


def matched(phi_a, lam_a, phi_b, lam_b):
    # the columns of b sorted on those of a: the assignment that maximises the MAC, the
    # gap of the eigenvalues breaking the ties; with the MAC of each pair
    m = np.asarray(dj.analysis.mac(phi_a, phi_b))
    gap = np.abs(lam_b[None, :] - lam_a[:, None]) / np.abs(lam_a[:, None])
    rows, cols = linear_sum_assignment((1.0 - m) + W_LAMBDA * gap)
    return cols, m[rows, cols]


# 1. the FOM tracked by sequential MAC (lambda expected: extrapolated from j - 1 and j)
order = np.zeros((MUS.size, N), int)
order[0] = np.arange(N)
seq = np.ones((MUS.size, N))             # MAC between the frictions j - 1 and j
for j in range(MUS.size - 1):
    now = lam["FOM"][j][order[j]]
    guess = now if j == 0 else 2 * now - lam["FOM"][j - 1][order[j - 1]]
    order[j + 1], seq[j + 1] = matched(phi["FOM"][j][:, order[j]], guess,
                                       phi["FOM"][j + 1], lam["FOM"][j + 1])
branch = {"FOM": np.take_along_axis(lam["FOM"], order, axis=1)}   # column k = branch k
# 2. ROM and ROM + homotopy matched to the tracked FOM at each friction
cross = {}
for name in ("ROM", "ROM + homotopy"):
    pick, cross[name] = np.zeros((MUS.size, N), int), np.zeros((MUS.size, N))
    for j in range(MUS.size):
        pick[j], cross[name][j] = matched(phi["FOM"][j][:, order[j]], branch["FOM"][j],
                                          phi[name][j], lam[name][j])
    branch[name] = np.take_along_axis(lam[name], pick, axis=1)
print(f"sequential MAC of the FOM: {int(np.sum(seq < 0.8))} steps below 0.8 out of "
      f"{seq[1:].size} (nearly equal modes: the doublets of the disc)")
for name in cross:
    print(f"MAC {name} / FOM: min {cross[name].min():.3f}")

# 3. the branches where a method departs from the FOM
f = {name: v.imag / (2e3 * np.pi) for name, v in branch.items()}     # kHz
sigma = {name: v.real for name, v in branch.items()}
gap_sigma = np.max([np.abs(sigma[n] - sigma["FOM"]) for n in cross], axis=(0, 1))
gap_freq = np.max([np.abs(f[n] - f["FOM"]) / f["FOM"] for n in cross], axis=(0, 1))
shown = np.flatnonzero((gap_sigma > D_SIGMA) | (gap_freq > D_FREQ))
print(f"{shown.size} branches out of {N} where a method departs from the FOM:")
for k in shown:
    worst = {n: np.max(np.abs(sigma[n][:, k] - sigma["FOM"][:, k])) for n in cross}
    print(f"  {f['FOM'][0, k]:6.2f} kHz at mu = 0: "
          f"|d sigma| max ROM {worst['ROM']:6.1f}, "
          f"ROM + homotopy {worst['ROM + homotopy']:.1e} 1/s; "
          f"|df|/f max {gap_freq[k]:.1e}")

# 4. the branch that departs the most and its partner of coalescence (the closest
#    branch in frequency at the friction of that gap): 2 modes x 3 methods = 6 curves
k = int(np.argmax(gap_sigma))
j = int(np.argmax(np.max([np.abs(sigma[n][:, k] - sigma["FOM"][:, k]) for n in cross],
                         axis=0)))
others = np.abs(f["FOM"][j] - f["FOM"][j, k])
others[k] = np.inf
pair = [k, int(np.argmin(others))]
print(f"the case shown: the branches of {f['FOM'][0, pair[0]]:.2f} and "
      f"{f['FOM'][0, pair[1]]:.2f} kHz at mu = 0, the largest gap at mu = {MUS[j]:.2f}")

fig, axes = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
for name in branch:
    for n, b in enumerate(pair):
        once = basis_seconds.get(name, 0.0)              # the basis, built once
        label = None if n else (f"{name}: {seconds[name] / MUS.size:.2f} s per friction"
                                + (f" + {once:.1f} s once for its basis"
                                   if once else ""))
        axes[0].plot(MUS, f[name][:, b], color=COLORS[name], label=label, **LINES[name])
        axes[1].plot(MUS, sigma[name][:, b], color=COLORS[name], **LINES[name])
for b in pair:                                   # each mode: its frequency at mu = 0
    axes[0].annotate(f"{f['FOM'][0, b]:.2f} kHz", (MUS[0], f["FOM"][0, b]),
                     xytext=(4, 6), textcoords="offset points", fontsize=9)
axes[0].set(ylabel="frequency (kHz)",
            title=f"The pair {f['FOM'][0, pair[0]]:.2f} / "
            f"{f['FOM'][0, pair[1]]:.2f} kHz "
            "(at mu = 0) that coalesces, where the methods depart the most")
axes[1].set(ylabel="growth rate sigma = Re lambda (1/s)",
            xlabel="friction coefficient mu")
axes[1].axhline(0.0, color="k", lw=0.8)                  # above: unstable
for ax in axes:
    ax.axvline(MU_REF, color="k", lw=0.6, ls=":")
    ax.grid(alpha=0.3)
axes[0].legend(loc="upper right",
               title="the time of linearize + modal_analysis (the static apart)")
fig.suptitle("CEA of the brake of Sadet et al.: FOM, ROM and ROM + homotopy against "
             "the friction")
fig.tight_layout()
plt.show()
```
::::

```{code-block} text
:class: dj-output

sequential MAC of the FOM: 24 steps below 0.8 out of 1040 (nearly equal modes: the doublets of the disc)
MAC ROM / FOM: min 0.806
MAC ROM + homotopy / FOM: min 1.000
12 branches out of 52 where a method departs from the FOM:
   11.79 kHz at mu = 0: |d sigma| max ROM    2.0, ROM + homotopy 2.2e-06 1/s; |df|/f max 6.8e-03
   15.31 kHz at mu = 0: |d sigma| max ROM   69.5, ROM + homotopy 5.7e-04 1/s; |df|/f max 6.1e-04
   15.61 kHz at mu = 0: |d sigma| max ROM    2.6, ROM + homotopy 6.7e-06 1/s; |df|/f max 6.3e-03
   15.66 kHz at mu = 0: |d sigma| max ROM   70.0, ROM + homotopy 5.7e-04 1/s; |df|/f max 6.0e-04
   15.73 kHz at mu = 0: |d sigma| max ROM  248.8, ROM + homotopy 8.8e-04 1/s; |df|/f max 2.4e-03
   15.73 kHz at mu = 0: |d sigma| max ROM  301.1, ROM + homotopy 5.9e-03 1/s; |df|/f max 2.2e-03
   15.77 kHz at mu = 0: |d sigma| max ROM  302.5, ROM + homotopy 5.9e-03 1/s; |df|/f max 2.2e-03
   15.77 kHz at mu = 0: |d sigma| max ROM  251.2, ROM + homotopy 8.7e-04 1/s; |df|/f max 2.3e-03
   18.87 kHz at mu = 0: |d sigma| max ROM  741.1, ROM + homotopy 3.4e-03 1/s; |df|/f max 4.7e-03
   19.67 kHz at mu = 0: |d sigma| max ROM    9.0, ROM + homotopy 3.8e-05 1/s; |df|/f max 1.2e-02
   19.67 kHz at mu = 0: |d sigma| max ROM  743.3, ROM + homotopy 3.3e-03 1/s; |df|/f max 5.1e-03
   19.88 kHz at mu = 0: |d sigma| max ROM    4.2, ROM + homotopy 2.0e-04 1/s; |df|/f max 5.3e-03
the case shown: the branches of 19.67 and 18.87 kHz at mu = 0, the largest gap at mu = 0.52
```

```{image} images/CEA_homotopique_04.png
:alt: Complex eigenvalue analysis of the brake of Sadet et al.: FOM, ROM and ROM + homotopy, figure 4
```

**What the figure shows.** Two modes, 19.67 and 18.87 kHz without friction, come closer as the
friction grows, and merge near $\mu = 0.5$: from there one is damped more and more and the
other one grows. This *coalescence* is the mechanism of squeal by mode coupling.

* ROM + homotopy stays on the full model over the whole sweep (the growth rate within
  0.01 1/s), with a basis built once, at $\mu = 0.6$.
* The ROM of real modes sees the coalescence too late: at $\mu = 0.52$ it calls the brake
  stable on this pair while the full model has it unstable, a gap of 740 1/s.
* The ROM is the fastest by far. It is a good first look, not a criterion near a coalescence.

## The shapes, mode by mode

The [MAC](https://en.wikipedia.org/wiki/Modal_assurance_criterion) compares two shapes, from 0
(unrelated) to 1 (the same). The AutoMAC of the full model first: its terms off the diagonal
are modes that look alike, the pairs that have merged. Then the full model against each
reduced model: the closer to the AutoMAC, the better.

```{code-block} python

j = int(np.argmin(np.abs(MUS - MU_REF)))                # the friction of the paper
fom, rom, homotopy = (phi[name][j] for name in METHODS)   # modes [n_dofs, N] at MU_REF
for other, name, path in ((fom, "FOM", "automac_fom"), (rom, "ROM", "mac_fom_rom"),
                          (homotopy, "ROM + homotopy", "mac_fom_homotopy")):
    title = "AutoMAC of the FOM" if other is fom else f"MAC FOM / {name}"
    display(dj.view.mac_figure(dj.analysis.mac(fom, other),
                               title=f"{title}, mu = {MUS[j]:.2f}",
                               xlabel=f"{name} mode", ylabel="FOM mode", tick_size=8,
                               path=f"results/{path}.pdf"))
```

::::{div} dj-figures
```{image} images/CEA_homotopique_05.png
:alt: Complex eigenvalue analysis of the brake of Sadet et al.: FOM, ROM and ROM + homotopy, figure 5
```
```{image} images/CEA_homotopique_06.png
:alt: Complex eigenvalue analysis of the brake of Sadet et al.: FOM, ROM and ROM + homotopy, figure 6
```
```{image} images/CEA_homotopique_07.png
:alt: Complex eigenvalue analysis of the brake of Sadet et al.: FOM, ROM and ROM + homotopy, figure 7
```
::::

## Pairing the modes by their eigenvalue alone

Without tracking, one would pair each mode with the one of the closest eigenvalue. The figure
gives the MAC of these pairs: the worst of the 52 modes, and the most unstable one.

```{code-block} python

exact = lam["FOM"]                       # the eigenvalues of the FOM, [n_mu, N]


def paired(name):
    # at each friction, the MAC of each mode of the FOM with the mode of the method
    # of the closest eigenvalue, [n_mu, N]
    out = []
    for j in range(MUS.size):
        near = np.abs(lam["FOM"][j][:, None] - lam[name][j][None, :]).argmin(axis=1)
        pairs = dj.analysis.mac(phi["FOM"][j], phi[name][j][:, near])
        out.append(np.diag(np.asarray(pairs)))
    return np.array(out)


fig, ax = plt.subplots(figsize=(8, 5))
for name in ("ROM", "ROM + homotopy"):
    values = paired(name)
    color = COLORS[name]
    ax.plot(MUS, values.min(axis=1), "o-", color=color, label=f"{name}: the worst mode")
    ax.plot(MUS, values[np.arange(MUS.size), np.argmax(exact.real, axis=1)], "s--",
            color=color, alpha=0.6, label=f"{name}: the most unstable mode")
ax.set(xlabel="friction coefficient mu", ylabel="MAC with the FOM",
       title="The modes paired by eigenvalue")
ax.axvline(MU_REF, color="k", lw=0.6, ls=":")
ax.grid(alpha=0.3)
ax.legend()
plt.show()
```

```{image} images/CEA_homotopique_08.png
:alt: Complex eigenvalue analysis of the brake of Sadet et al.: FOM, ROM and ROM + homotopy, figure 8
```

With ROM + homotopy, the closest eigenvalue is always the right mode. With the ROM, the most
unstable mode is right (its MAC stays near 1), but from $\mu = 0.08$ at least one mode is
paired with an unrelated neighbour (MAC 0): two modes cross in frequency and the small error
of the ROM swaps them. This is why the branches above are tracked by their shapes.

## See also

* {doc}`/analyses/complex_modes`
* {doc}`/models/reduced_models`
* {doc}`/theory/eigenproblems`
* {doc}`/theory/reduction`
