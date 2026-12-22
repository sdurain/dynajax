<!-- Written by tools/site/examples.py from examples/basic_examples/03_harmonic_beam_1d.ipynb (run 69e5ec9e73ff4a1c): edit the notebook. -->
# Harmonic response of a beam in 1D elements

{repo}`Notebook on GitHub <examples/basic_examples/03_harmonic_beam_1d.ipynb>` · {download}`Download it <../../../examples/basic_examples/03_harmonic_beam_1d.ipynb>` · {repo}`beam_1d.msh <examples/geom_basic/beam_1d.msh>` · {repo}`beam_1d.geo <examples/geom_basic/beam_1d.geo>`

A 1 m clamped-free steel beam, cross-section 50 mm × 10 mm, meshed with 20 beam elements
(`../geom_basic/beam_1d.geo`). A 1 N harmonic force along z, applied at the free end, makes
it vibrate in its weak plane. The tip displacement per newton is the **receptance**
$H(\omega)$. For an undamped Euler-Bernoulli beam, it is known exactly:

$$H(\omega) = \frac{\sin\beta L \cosh\beta L - \cos\beta L \sinh\beta L}
{E I \beta^3 (1 + \cos\beta L \cosh\beta L)}, \qquad \beta^4 = \frac{\rho A \omega^2}{E I}$$

Its poles are the bending natural frequencies, $f_n = \dfrac{(\beta_n L)^2}{2\pi L^2}
\sqrt{\dfrac{EI}{\rho A}}$ with $\beta_n L$ = 1.8751; 4.6941; 7.8548; 10.9955...

```{code-block} python

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # shared GPU
import logging
import jax
import numpy as np
import matplotlib.pyplot as plt
import dyna_jax as dj
logging.basicConfig(level=logging.INFO)
CPU = jax.devices("cpu")[0]
jax.config.update("jax_default_device", CPU)      # small model: everything on the CPU

import jax.numpy as jnp
MESH = "../geom_basic/beam_1d.msh"              # meshed from beam_1d.geo (gmsh)
L, B, H = 1.0, 0.05, 0.01                       # length, width y, thickness z (m)
E, NU, RHO = 210e9, 0.3, 7850.0                 # steel (Pa, -, kg/m3)
A = B * H                                       # cross-section area (m2)
I_Y, I_Z = B * H**3 / 12, H * B**3 / 12         # bending moments of inertia (m4)
J = B * H**3 / 3 * (1 - 0.63 * H / B)           # approximate torsion constant (m4)
ALPHA, BETA = 2.0, 1e-5                         # Rayleigh, C = a M + b K (1/s, s)
F_MAX = 400.0                                   # frequency band (Hz)
```

## Model setup

Components of the gmsh file: `beam` (the segments), the nodes `clamp`, `middle` and `tip`.
A beam element has 6 dofs per node (3 translations, 3 rotations); its cross-section is given
by `area`, `inertia_y`, `inertia_z` and `torsion`, and `orientation` sets the local y axis of
the cross-section (here the global y axis). Rayleigh damping, C = α M + β K, is declared by
`damping`: its named values `"damping.mass"` and `"damping.stiffness"` can be changed at
solve time, without rebuilding the model.

```{code-block} python

deck = dj.exchange.read_deck(MESH, units="m")
mesh = dj.model.Mesh.from_deck(deck)
model = dj.model.Setup(mesh)
model.material("steel", E=E, nu=NU, rho=RHO)
model.elements("beam", cells="beam", formulation="beam", area=A, inertia_y=I_Y,
               inertia_z=I_Z, torsion=J, orientation=(0.0, 1.0, 0.0))
model.displacement("clamp", nodes="clamp",
                   x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0)   # clamped end
model.force("excitation", nodes="tip", z=1.0)                      # 1 N along z
model.damping(mass=ALPHA, stiffness=BETA)                          # Rayleigh
structure = model.build()
print(f"{mesh.n_nodes} nodes, {mesh.n_cells} beams, "
      f"{structure.dofmap.n_free} free dofs")
```

```{code-block} text
:class: dj-output

21 nodes, 20 beams, 120 free dofs
```

```{code-block} python

scene = dj.view.scene(structure)            # the model alone
dj.view.show(scene)
```

```{image} images/03_harmonic_beam_1d_01.png
:alt: Harmonic response of a beam in 1D elements, figure 1
```

## The natural frequencies

The bending modes along z (weak plane) are the peaks of the receptance; those along y (strong
plane), the torsion and the axial modes are not excited by the force along z.

```{code-block} python

modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 6)
BETA_L = np.array([1.8751, 4.6941, 7.8548, 10.9955])


def bending(inertia):
    return BETA_L**2 / (2 * np.pi * L**2) * np.sqrt(E * inertia / (RHO * A))


print("FE (Hz)                :", np.round(np.asarray(modes.frequencies), 2))
print("bending along z (Hz)   :", np.round(bending(I_Y), 2))
print("bending along y (Hz)   :", np.round(bending(I_Z), 2))
```

```{code-block} text
:class: dj-output

FE (Hz)                : [  8.36  41.76  52.35 146.57 260.93 287.15]
bending along z (Hz)   : [  8.36  52.36 146.61 287.3 ]
bending along y (Hz)   : [  41.78  261.81  733.07 1436.5 ]
```

## The undamped receptance, compared with the exact solution

`harmonic_analysis(structure, values, {"frequency": f})` solves $(K - \omega^2 M + i\omega C)\,u
= f$ at each frequency `f` (in Hz); `displacement` is the complex amplitude
[n_frequencies, n_nodes, 6]. Here the named values set the damping to zero.

```{code-block} python

f = jnp.linspace(1.0, F_MAX, 1600)
tip = int(mesh.node_sets["tip"][0])
undamped = {"damping.mass": 0.0, "damping.stiffness": 0.0}
H_fe = np.asarray(dj.analysis.harmonic_analysis(structure, undamped, {"frequency": f})
                  .displacement[:, tip, 2])

w = 2 * np.pi * np.asarray(f)
bL = (RHO * A * w**2 / (E * I_Y))**0.25 * L
H_ex = ((np.sin(bL) * np.cosh(bL) - np.cos(bL) * np.sinh(bL))
        / (E * I_Y * (bL / L)**3 * (1 + np.cos(bL) * np.cosh(bL))))
error = np.abs(H_fe - H_ex) / np.abs(H_ex)
print(f"at {float(f[0]):g} Hz: FE {abs(H_fe[0]):.5e} m/N, "
      f"exact {abs(H_ex[0]):.5e} m/N")
print(f"median relative error over the band: {100 * np.median(error):.2f} %")
```

```{code-block} text
:class: dj-output

at 1 Hz: FE 3.86330e-04 m/N, exact 3.86330e-04 m/N
median relative error over the band: 0.28 %
```

```{code-block} python

fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax.semilogy(f, np.abs(H_ex), "k-", lw=2, label="exact Euler-Bernoulli")
ax.semilogy(f, np.abs(H_fe), "--", color="#eb6834", label="dyna_jax, 20 beams")
ax.set(ylabel="|H| (m/N)", title="Tip receptance, undamped")
ax.legend()
bx.semilogy(f, 100 * error)
bx.set(xlabel="frequency (Hz)", ylabel="error (%)")
for a in (ax, bx):
    a.grid(alpha=0.3, which="both")
fig.tight_layout()
plt.show()
```

```{image} images/03_harmonic_beam_1d_02.png
:alt: Harmonic response of a beam in 1D elements, figure 2
```

The error stays below 1 % almost everywhere; it only rises very close to the peaks and the
antiresonances, where a small frequency difference gives a large relative error. It grows with
frequency: 20 elements describe the higher modes less and less well.

## The damped response: amplitude and phase

With the declared damping (α = 2 1/s, β = 1e-5 s), the peaks are finite. The tip phase loses
180° at each resonance and regains it at each antiresonance (a dip).

```{code-block} python

res = dj.analysis.harmonic_analysis(structure, None, {"frequency": f})
H_damped = np.asarray(res.displacement[:, tip, 2])
middle = int(mesh.node_sets["middle"][0])
H_mid = np.asarray(res.displacement[:, middle, 2])

fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax.semilogy(f, np.abs(H_ex), color="0.75", label="exact, undamped")
ax.semilogy(f, np.abs(H_damped), label="tip, damped")
ax.semilogy(f, np.abs(H_mid), label="middle, damped")
ax.set(ylabel="|u_z| / F (m/N)", title="Response to 1 N at the tip")
ax.legend()
bx.plot(f, np.degrees(np.angle(H_damped)), label="tip")
bx.plot(f, np.degrees(np.angle(H_mid)), label="middle")
bx.set(xlabel="frequency (Hz)", ylabel="phase (°)", yticks=[-180, -90, 0, 90, 180])
bx.legend()
for a in (ax, bx):
    a.grid(alpha=0.3)
fig.tight_layout()
plt.show()
```

```{image} images/03_harmonic_beam_1d_03.png
:alt: Harmonic response of a beam in 1D elements, figure 3
```

## The mode shapes

```{code-block} python

scene = dj.view.scene(structure, modes)     # one step per mode
for k in range(3):
    dj.view.show(scene, step=k, size=(800, 400))
```

::::{div} dj-figures
```{image} images/03_harmonic_beam_1d_04.png
:alt: Harmonic response of a beam in 1D elements, figure 4
```
```{image} images/03_harmonic_beam_1d_05.png
:alt: Harmonic response of a beam in 1D elements, figure 5
```
```{image} images/03_harmonic_beam_1d_06.png
:alt: Harmonic response of a beam in 1D elements, figure 6
```
::::

## See also

* {doc}`/analyses/harmonic`
* {doc}`/materials/damping`
* {doc}`/theory/frequency_response`
