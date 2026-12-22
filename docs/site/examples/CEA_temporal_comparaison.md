<!-- Written by tools/site/examples.py from examples/usecase/CEA_temporal_comparaison.ipynb (run 2333a01e7f25be58): edit the notebook. -->
# Squeal of a pin-on-disc: complex eigenvalues against a reduced transient analysis

{repo}`Notebook on GitHub <examples/usecase/CEA_temporal_comparaison.ipynb>` · {download}`Download it <../../../examples/usecase/CEA_temporal_comparaison.ipynb>` · {repo}`pin_disc.msh <examples/geom_usecase/pin_disc.msh>`

A laboratory bench that squeals: a cast-iron disc turning at 200 rpm, an aluminium blade
pressed at both ends, a steel mass and an orthotropic friction pad, with the measured
topography of the contact interface as an initial gap. The mesh is
`../geom_usecase/pin_disc.msh` (gmsh, 97,872 hex8).

Two ways to predict the squeal are compared on the same model:

1. **In frequency**: the complex eigenvalue analysis (CEA) at the sliding equilibrium gives
   the unstable modes, each with its frequency and its growth rate.
2. **In time**: a transient analysis, 120,000 steps of 1 µs, lets the vibration grow by
   itself. The full model is too large for it: a reduced model is integrated, on the GPU.

If both are right, the transient must grow at the frequency and at the rate of the CEA.

```{code-block} python

import os
os.environ.pop("JAX_PLATFORMS", None)              # JAX chooses the best device
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import logging
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.interpolate import RBFInterpolator
import dyna_jax as dj
logging.basicConfig(level=logging.INFO)
CPU = jax.devices("cpu")[0]
GPU = next((d for d in jax.devices() if d.platform == "gpu"), CPU)
jax.config.update("jax_default_device", CPU)   # full model on the CPU (PARDISO)

MESH = "../geom_usecase/pin_disc.msh"
MU, OMEGA = 0.46, -2 * np.pi * 200 / 60      # friction; 200 rpm, clockwise seen from +z
THETA, PHI, FORM = -38e-6, -6e-6, -64e-6     # topography of the contact interface (m)
DESCENT = -1.45e-4                        # imposed at both ends of the blade (m)
```

## The topography of the contact

The pad is not flat: its worn surface was measured, and fitted by a polynomial. Two small tilts
(38 and 6 µm for a length of 20 mm) set it on the disc. The distance of each node of the pad to
the highest point is its **initial gap**: the pad touches first by its summits, and only a part
of its face carries the load.

```{code-block} python

def topography_gap(nodes):
    # the initial gap of each pair: two tilts and the measured form of the pad
    x, y = nodes[:, 0], nodes[:, 1]
    yn = y - y.min()
    shape = (-10.37291 * x**3 + 4.20395 * yn**3 - 0.88392 * x**2 * yn + 0.63538 * yn**3
             + 0.47046 * x**2 - 0.00447 * yn**2 - 0.02221 * x * yn - 0.00566 * x
             - 0.00128 * yn + 0.00002)
    # the form, measured 1.5 mm from the edges, extrapolated beyond
    inside = ((np.abs(x) <= 0.01025 - 1.5e-3) & (y >= 0.09 + 1.5e-3)
              & (y <= 0.11 - 1.5e-3))
    points = np.column_stack([x, y])
    shape[~inside] = RBFInterpolator(points[inside], shape[inside])(points[~inside])
    shape = (shape.max() - shape) / (shape.max() - shape.min())
    topo = -50.0 * THETA * x - 50.0 * PHI * y + FORM * shape
    return topo.max() - topo
```

## The model and its sliding equilibrium

Four materials, each with its Rayleigh damping; the hub of the disc is clamped; the blade is
pushed down by 145 µm at both ends, which presses the pad. The contact carries the friction,
the topography (`gap=` takes the function above) and the rotation of the disc: the mesh does
not turn, the disc slides under the pad at $\omega \times r$.

The elements are hexahedra with B-bar integration. `static_analysis` then solves the contact
and the friction together, and says how many pairs are open, stuck and sliding.

```{code-block} python

deck = dj.exchange.read_deck(MESH, units="m")
mesh = dj.model.Mesh.from_deck(deck)
model = dj.model.Setup(mesh)
# the materials, with a Rayleigh damping per part (alpha 1/s, beta s)
model.material("disc", E=130e9, nu=0.21, rho=7110.0,                 # disc, cast iron
               damping_mass=13.0, damping_stiffness=1e-6)
model.material("blade", E=77e9, nu=0.32, rho=2760.0,                 # blade, aluminium
               damping_mass=38.0, damping_stiffness=1e-6)
model.material("mass", E=210e9, nu=0.3, rho=7850.0,                  # mass, steel
               damping_mass=13.0, damping_stiffness=1e-6)
model.material("pad", law="orthotropic_elastic", rho=2400.0,         # pad, orthotropic
               Ex=2e9, Ey=1.7e9, Ez=2e9, nu_xy=0.15 * 2e9 / 1.7e9,
               nu_yz=0.15 * 1.7e9 / 2e9, nu_xz=0.15,
               G_xy=869565217.0, G_yz=739130435.0, G_xz=869565217.0,
               damping_mass=350.0, damping_stiffness=1e-6)
model.assign("disc", cells="DISC")
model.assign("blade", cells="LAME")
model.assign("mass", cells="MASS")
model.assign("pad", cells="PATIN")
model.elements("all", integration="bbar")                            # B-bar hex8
model.displacement("hub", nodes="CL_DISC", x=0.0, y=0.0, z=0.0)      # clamped hub
model.displacement("press", nodes=["BC_ENTRE", "BC_SORTI"], x=0.0, y=0.0,
                   z=DESCENT)                                        # ends of the blade
model.contact("rub", slave="CONTACTNODE", master="TARGETNODE", friction=MU,
              gap=topography_gap, drive="rotation", omega=OMEGA, axis="z")
structure = model.build()
res = dj.analysis.static_analysis(structure)
print("statuses (open, stuck, sliding):",
      np.bincount(np.asarray(res.contact.status), minlength=3).tolist())
```

```{code-block} text
:class: dj-output

statuses (open, stuck, sliding): [356, 0, 85]
```

The normal force on the pad, node by node, then the displacement of the whole bench. The pad
carries on one edge only: 85 pairs of 441 slide, the 356 others are open.

```{code-block} python

normal = res.contact["rub"].normal        # the normal force of each pair (N)
print(f"resultant normal force: {float(normal.sum()):.2f} N")
scene = dj.view.scene(structure, res)
dj.view.show(scene, field="contact_force", on="CONTACTNODE", warp=None)
dj.view.show(scene, field="displacement", warp=None)
```

```{code-block} text
:class: dj-output

resultant normal force: 201.83 N
```

::::{div} dj-figures
```{image} images/CEA_temporal_comparaison_01.png
:alt: Squeal of a pin-on-disc: complex eigenvalues against a reduced transient analysis, figure 1
```
```{image} images/CEA_temporal_comparaison_02.png
:alt: Squeal of a pin-on-disc: complex eigenvalues against a reduced transient analysis, figure 2
```
::::

## In frequency: the complex eigenvalue analysis

`linearize` gives the stiffness, the mass and the damping about the equilibrium; the friction
makes the stiffness nonsymmetric, so the eigenvalues $\lambda = \sigma + i\omega$ are complex.
A mode of $\sigma > 0$ is unstable: a disturbance grows as $e^{\sigma t}$ at the frequency
$\omega / 2\pi$.

```{code-block} python

system = dj.analysis.linearize(structure, res)
modes = dj.analysis.modal_analysis(
    system.stiffness, system.mass, 40, C=system.damping,
    settings=dj.analysis.modal_settings(symmetric=False))
lam = np.asarray(modes.eigenvalues)          # lambda = sigma + i omega
f = lam.imag / (2 * np.pi)                   # frequencies (Hz)
sigma = lam.real                             # growth rates (1/s)
grows = np.flatnonzero(sigma > 0)            # unstable modes
print(f"{grows.size} unstable modes")
for j in grows[np.argsort(-sigma[grows])]:
    print(f"  mode {j}: f = {f[j]:.2f} Hz, sigma = {sigma[j]:.3f} 1/s")

k = int(grows[np.argmax(sigma[grows])])      # the most unstable
print(f"shown: mode {k}, f = {f[k]:.2f} Hz, sigma = {sigma[k]:.3f} 1/s")
modes_full = modes._replace(modes=system.free_dofs(modes.modes))   # free -> all dofs
scene = dj.view.scene(structure, modes_full)
shape = np.asarray(structure.dofmap.expand(system.free_dofs(modes.modes[:, k])))
vmax = np.linalg.norm(np.abs(shape), axis=1).max()   # the largest displacement
dj.view.show(scene, step=k, field="displacement", size=(900, 600), warp=None,
             clim=(0.0, vmax * 0.08), edges=True)
```

```{code-block} text
:class: dj-output

1 unstable modes
  mode 9: f = 2653.50 Hz, sigma = 175.545 1/s
shown: mode 9, f = 2653.50 Hz, sigma = 175.545 1/s
```

```{image} images/CEA_temporal_comparaison_03.png
:alt: Squeal of a pin-on-disc: complex eigenvalues against a reduced transient analysis, figure 3
```

## The reduced model

A basis of two kinds of vectors:

* the first **50 modes** of the bench without contact, for its vibration;
* the **static modes** of the contact pairs and of the loads, for the local deformation under
  each contact node, that no low mode holds.

Every contact pair stays in the reduced model with its own gap, its own status and its own
friction: the reduction is on the structure, not on the contact.

```{code-block} python

K = structure.stiffness()
modal = dj.analysis.modal_analysis(K, structure.mass(), 50,
                                   cache="results/pin_disc_modes.npz")
static = dj.reduction.static_basis(structure, ["rub", "loads"],
                                   cache="results/pin_disc_static.npz")
basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=K)
reduced = dj.reduction.reduce(basis, structure)
print(reduced)
```

```{code-block} text
:class: dj-output

ReducedModel(1379 dofs, K_r I: 1323 rows of pairs, 6 load values; 882 kept nodes)
```

## In time: the transient analysis

The reduced model starts at rest from its own sliding equilibrium. No disturbance is added: the
round-off is enough to start an unstable mode. The scheme is the generalized-α with
$\rho_\infty = 0.5$, which damps the frequencies the step does not resolve. `observe=` keeps
one quantity, the normal force of each pair, instead of every displacement of 120,000 steps.

```{code-block} python

DURATION, STEP = 0.120, 1e-6
steps = round(DURATION / STEP)
settings = dj.analysis.transient_settings(rho_inf=0.5)
reduced_on = jax.device_put(reduced, GPU)
with jax.default_device(GPU):
    instants = jnp.arange(steps + 1) * STEP
    pressed = dj.analysis.static_analysis(reduced_on)
    motion = dj.analysis.transient_analysis(
        reduced_on, {}, {"time": instants}, pressed, settings=settings,
        observe={"Pn": lambda r: r.contact["rub"].normal})
print(f"ok: {bool(motion.ok)}, {motion.message}")
```

```{code-block} text
:class: dj-output

ok: True, successful
```

## The growth of the squeal

The sum of the normal forces against time, and its spectrogram. Nothing is visible for 80 ms:
the unstable mode grows from the round-off, by a factor $e$ every 6 ms. Then one frequency comes
out of the silence, near 2.65 kHz.

```{code-block} python

t = 1e3 * np.asarray(instants)                  # ms
P = np.asarray(motion.observed["Pn"])           # [n_instants, n_pairs] (N)
S = P.sum(axis=1)                               # the sum of the normal forces

fig, (ax, axs) = plt.subplots(1, 2, figsize=(13, 4))
ax.plot(t, S, lw=1.2)
ax.set(xlabel="time (ms)", ylabel="sum of normal forces (N)")
ax.grid(alpha=0.3)
f_s, t_s, power = signal.spectrogram(S - S.mean(), fs=1.0 / STEP, nperseg=4096,
                                     noverlap=3072)
shown = f_s <= 8e3                              # up to 8 kHz, where the squeal is
db = 10 * np.log10(power[shown] + 1e-30)
image = axs.pcolormesh(1e3 * t_s, f_s[shown] / 1e3, db, shading="auto", cmap="magma",
                       vmin=db.max() - 60, vmax=db.max())
fig.colorbar(image, ax=axs, label="dB (N²/Hz)", pad=0.01)
axs.set(xlabel="time (ms)", ylabel="frequency (kHz)", title="spectrogram")
fig.tight_layout()
plt.show()
```

```{image} images/CEA_temporal_comparaison_04.png
:alt: Squeal of a pin-on-disc: complex eigenvalues against a reduced transient analysis, figure 4
```

## The comparison

The growth is linear as long as the vibration is small: the logarithm of its envelope is then a
straight line, whose slope is $\sigma$. The signal is filtered around its dominant frequency,
its envelope and its phase are those of the analytic signal (Hilbert), and two lines are
fitted, one for the growth rate, one for the frequency.

```{code-block} python

fs = 1.0 / STEP
x = S - S.mean()
f_w, p_w = signal.welch(x[-20000:], fs=fs, nperseg=8192)
f0 = f_w[np.argmax(p_w)]                       # the dominant frequency, last 20 ms
sos = signal.butter(4, [0.85 * f0, 1.15 * f0], btype="bandpass", fs=fs, output="sos")
z = signal.hilbert(signal.sosfiltfilt(sos, x))  # the analytic signal, band f0 +- 15 %
env = np.abs(z)
grow = (env > 1e-3 * env.max()) & (env < 0.3 * env.max()) & (t < t[-1] - 2.0)
sigma_fit = np.polyfit(1e-3 * t[grow], np.log(env[grow]), 1)[0]      # the linear growth
f_fit = np.polyfit(1e-3 * t[grow], np.unwrap(np.angle(z[grow])), 1)[0] / (2 * np.pi)
onset = t[np.argmax(env > 0.01)]
print(f"transient: f = {f_fit:.1f} Hz, sigma = {sigma_fit:.1f} 1/s "
      f"(CEA: {f[k]:.1f} Hz, {sigma[k]:.1f} 1/s); the envelope reaches 0.01 N at "
      f"{onset:.1f} ms")
```

```{code-block} text
:class: dj-output

transient: f = 2656.4 Hz, sigma = 169.3 1/s (CEA: 2653.5 Hz, 175.5 1/s); the envelope reaches 0.01 N at 90.9 ms
```

**The two analyses agree**: 2,656 Hz in time against 2,653 Hz in frequency (0.1 %), and a growth
rate of 169 1/s against 176 1/s (4 %). They share the model of the bench, not the method: one
solves an eigenvalue problem of the full model, the other integrates the reduced model step by
step, its contact free to open and to stick. The CEA takes one solve and says which mode squeals;
the transient also gives what the CEA cannot, the amplitude reached once the contact opens, if
it is run long enough.

## See also

* {doc}`/analyses/complex_modes`
* {doc}`/analyses/transient`
* {doc}`/solvers/devices`
* {doc}`/theory/contact`
* {doc}`/theory/time_integration`
