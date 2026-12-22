# Performance

How the time and the memory of DynaJAX grow with the size of the model, on four problems, on a CPU and on a GPU. Every
figure was measured: a size that was not measured is not drawn.

## What is measured

The curves add three phases, timed apart:

1. **Setup**: from the mesh to a {py:class}`~dyna_jax.model.Structure`, with the numbering of its unknowns and the
   pattern of K and M.
2. **Forward**: the analysis, from the values to one number, its assembly included.
3. **Backward**: the backward pass alone, which gives the gradient of that number with respect to Young's modulus of
   **every cell**. It is the function that `jax.vjp` returns, compiled and called by itself.

Each phase is called once, which compiles it, then at least three times: the tables give the **median** of these calls,
and the **range** (largest minus smallest, forward and backward together) relative to it. **Compilation** is apart, all
the programs of the three phases together; a process pays it once. The memory is the **peak** at the end of the backward
pass: the RAM of the whole process (Python and JAX take about 0.6 GB of it, 0.8 GB with a GPU), and on the GPU what JAX
allocated on the card. Each measure runs in its own process. Both devices take the default solver of the library.

<!-- table machine -->

| | |
|---|---|
| Date | 2026-12-22 |
| CPU | one socket of a workstation: Intel Xeon Gold 5215 @ 2.50GHz, 10 cores, 20 threads |
| GPU | Tesla V100S-PCIE-32GB, driver 560.35.03 |
| Memory | 1007 GiB |
| Versions | JAX and jaxlib 0.11.2, NumPy 2.5.4, SciPy 1.18.1, Diffrax 0.7.2 |
| Precision | float64 |

<!-- end -->

## Static analysis of a beam

A steel beam of 4 m × 1 m × 1 m in hex8 cells, clamped at one end and bent by a force at the other. The number is the
deflection of its tip. The CPU factorizes K by PARDISO; the GPU solves by a conjugate gradient with Jacobi.

![The bent beam, coloured by its displacement](_static/performance/static-model-light.png){.only-light width=460px}
![The bent beam, coloured by its displacement](_static/performance/static-model-dark.png){.only-dark width=460px}

::::{div} dj-figures
![Static analysis, time against the size](_static/performance/static-time-light.svg){.only-light}
![Static analysis, time against the size](_static/performance/static-time-dark.svg){.only-dark}

![Static analysis, peak memory against the size](_static/performance/static-memory-light.svg){.only-light}
![Static analysis, peak memory against the size](_static/performance/static-memory-dark.svg){.only-dark}
::::

<!-- table static -->

| | Free dofs | Setup | Forward | Backward | Range | Compilation | RAM | GPU memory |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| CPU | 1 200 | 19.0 ms | 26.3 ms | 4.80 ms | 17 % | 2.80 s | 0.96 GB | — |
| CPU | 7 776 | 110 ms | 133 ms | 26.9 ms | 18 % | 2.77 s | 1.80 GB | — |
| CPU | 55 488 | 820 ms | 1.03 s | 188 ms | 2 % | 2.89 s | 3.44 GB | — |
| CPU | 180 000 | 3.30 s | 6.07 s | 667 ms | 1 % | 3.29 s | 8.01 GB | — |
| CPU | 418 176 | 8.34 s | 23.4 s | 1.63 s | 2 % | 3.23 s | 17.89 GB | — |
| CPU | 806 880 | 16.3 s | 80.4 s | 3.62 s | 2 % | 3.95 s | 35.58 GB | — |
| GPU | 1 200 | 17.4 ms | 7.07 ms | 6.17 ms | 5 % | 4.53 s | 1.06 GB | 0.11 GB |
| GPU | 7 776 | 100 ms | 14.7 ms | 14.3 ms | 7 % | 4.55 s | 1.10 GB | 0.21 GB |
| GPU | 55 488 | 730 ms | 62.7 ms | 57.3 ms | 7 % | 4.80 s | 1.68 GB | 1.13 GB |
| GPU | 180 000 | 2.77 s | 234 ms | 216 ms | 3 % | 5.86 s | 3.17 GB | 3.65 GB |
| GPU | 418 176 | 6.80 s | 645 ms | 582 ms | 0 % | 5.52 s | 6.05 GB | 7.78 GB |
| GPU | 806 880 | 13.3 s | 1.57 s | 1.36 s | 0 % | 6.29 s | 10.80 GB | 16.16 GB |

CPU: the measure of 1 382 976 free dofs, each phase called four times at least, exceeded its budget of 900 s.
GPU: 1 382 976 free dofs ran out of GPU memory in the backward phase.

<!-- end -->

* The GPU is faster at every size, 6.2 times at 806 880 free dofs. Its forward analysis is 51 times faster there;
  what remains is the setup, done on the host for both devices: 82 % of the total of the GPU.
* On the CPU the backward pass costs 5 % of the forward one at 806 880 free dofs: it solves once more with the factors
  of the forward pass. The conjugate gradient keeps no factors, and its backward pass costs about as much as its
  forward one.
* At 806 880 free dofs the process holds 36 GB of RAM on the CPU; on the GPU, 16 GB of the card.

## Ten modes of a beam

The same beam without its force: its ten first modes, K and M assembled each time. The number is the sum of the ten
frequencies. The CPU takes Lanczos (ARPACK) on a PARDISO factorization, the GPU LOBPCG with Jacobi.

![The second bending mode of the beam](_static/performance/modal-model-light.png){.only-light width=460px}
![The second bending mode of the beam](_static/performance/modal-model-dark.png){.only-dark width=460px}

::::{div} dj-figures
![Ten modes, time against the size](_static/performance/modal-time-light.svg){.only-light}
![Ten modes, time against the size](_static/performance/modal-time-dark.svg){.only-dark}

![Ten modes, peak memory against the size](_static/performance/modal-memory-light.svg){.only-light}
![Ten modes, peak memory against the size](_static/performance/modal-memory-dark.svg){.only-dark}
::::

<!-- table modal -->

| | Free dofs | Setup | Forward | Backward | Range | Compilation | RAM | GPU memory |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| CPU | 1 200 | 18.8 ms | 55.2 ms | 4.18 ms | 12 % | 1.58 s | 0.94 GB | — |
| CPU | 7 776 | 99.5 ms | 459 ms | 54.3 ms | 7 % | 1.63 s | 1.56 GB | — |
| CPU | 55 488 | 832 ms | 4.22 s | 256 ms | 3 % | 1.75 s | 4.58 GB | — |
| CPU | 180 000 | 3.31 s | 20.3 s | 704 ms | 2 % | 2.21 s | 8.23 GB | — |
| CPU | 418 176 | 8.36 s | 63.9 s | 1.57 s | 2 % | 2.16 s | 19.03 GB | — |
| GPU | 1 200 | 17.4 ms | 203 ms | 0.15 ms | 2 % | 4.24 s | 1.15 GB | 0.11 GB |
| GPU | 7 776 | 100 ms | 865 ms | 0.54 ms | 8 % | 4.26 s | 1.18 GB | 0.22 GB |
| GPU | 55 488 | 727 ms | 6.96 s | 3.27 ms | 2 % | 4.43 s | 1.68 GB | 1.09 GB |
| GPU | 180 000 | 2.70 s | 13.2 s | 10.5 ms | 10 % | 5.32 s | 3.17 GB | 3.36 GB |
| GPU | 418 176 | 6.81 s | 37.4 s | 23.2 ms | 3 % | 5.09 s | 6.05 GB | 7.03 GB |
| GPU | 806 880 | 13.2 s | 81.3 s | 47.1 ms | 2 % | 5.95 s | 10.81 GB | 13.51 GB |

CPU: the measure of 806 880 free dofs, each phase called four times at least, exceeded its budget of 900 s.
GPU: 1 382 976 free dofs ran out of GPU memory in the recorded forward phase.

<!-- end -->

* Up to 105 840 free dofs the CPU is faster: LOBPCG iterates where Lanczos works on a factorization, and at 1 200
  free dofs the GPU takes 2.8 times as long. From 180 000 free dofs on, the GPU is faster, 1.7 times at 418 176 free
  dofs, and it reaches 806 880 free dofs in 95 s, where the CPU exceeds the budget.
* The backward pass is almost free: the derivative of a frequency is a product of its mode with the derivatives of K
  and M, cell by cell, without a solve. It takes 2 % of the forward pass on the CPU at 418 176 free dofs, 47 ms on the
  GPU at 806 880.

## Implicit transient of a beam

The beam starts from rest when the force is applied, and 50 steps of generalized-alpha follow it for 20 ms. The number
is the last deflection of the tip. The CPU factorizes the matrix of the step once for all the steps; the GPU runs a
conjugate gradient with Jacobi at every step.

![The beam at 4.8 ms, coloured by its speed](_static/performance/transient-model-light.png){.only-light width=460px}
![The beam at 4.8 ms, coloured by its speed](_static/performance/transient-model-dark.png){.only-dark width=460px}

::::{div} dj-figures
![Implicit transient, time against the size](_static/performance/transient-time-light.svg){.only-light}
![Implicit transient, time against the size](_static/performance/transient-time-dark.svg){.only-dark}

![Implicit transient, peak memory against the size](_static/performance/transient-memory-light.svg){.only-light}
![Implicit transient, peak memory against the size](_static/performance/transient-memory-dark.svg){.only-dark}
::::

<!-- table transient -->

| | Free dofs | Setup | Forward | Backward | Range | Compilation | RAM | GPU memory |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| CPU | 1 200 | 18.9 ms | 169 ms | 409 ms | 6 % | 8.38 s | 1.09 GB | — |
| CPU | 7 776 | 101 ms | 1.05 s | 2.50 s | 1 % | 8.30 s | 1.78 GB | — |
| CPU | 55 488 | 846 ms | 6.46 s | 15.9 s | 1 % | 8.56 s | 8.50 GB | — |
| CPU | 180 000 | 3.30 s | 25.7 s | 139 s | 1 % | 8.99 s | 27.48 GB | — |
| GPU | 1 200 | 17.3 ms | 198 ms | 551 ms | 1 % | 12.3 s | 1.19 GB | 0.11 GB |
| GPU | 7 776 | 95.1 ms | 524 ms | 1.46 s | 0 % | 12.2 s | 1.22 GB | 0.19 GB |
| GPU | 55 488 | 736 ms | 2.11 s | 5.69 s | 0 % | 13.1 s | 1.69 GB | 1.08 GB |
| GPU | 180 000 | 2.77 s | 7.92 s | 21.4 s | 0 % | 14.9 s | 3.17 GB | 3.39 GB |
| GPU | 418 176 | 6.89 s | 21.6 s | 58.7 s | 0 % | 14.7 s | 5.92 GB | 7.63 GB |

CPU: the measure of 418 176 free dofs, each phase called four times at least, exceeded its budget of 900 s.
GPU: the measure of 806 880 free dofs, each phase called four times at least, exceeded its budget of 900 s.

<!-- end -->

* The backward pass runs the 50 steps backwards and computes the forward ones again from checkpoints: 3.4 times
  the forward pass on the CPU at 105 840 free dofs, 2.7 times on the GPU.
* At 1 200 free dofs the CPU is faster, 597 ms against 766 ms. From 3 528 free dofs on, the GPU is faster, 3.7 times at
  105 840 free dofs; it goes to 418 176 free dofs, the CPU to 180 000.
* The factorization of cuDSS makes the GPU faster still (next section).

## Frictional contact of a block

A polymer block of 1 mm × 1 mm × 0.5 mm, pressed by 1 µm on a rigid plane with a friction of 0.3: its centre sticks, its
edges slide. The number is the force of the press. A damped Newton solves the contact, each step by the solver of the
static analysis.

![The face in contact, turned upwards, coloured by its slip](_static/performance/contact-model-light.png){.only-light width=460px}
![The face in contact, turned upwards, coloured by its slip](_static/performance/contact-model-dark.png){.only-dark width=460px}

::::{div} dj-figures
![Frictional contact, time against the size](_static/performance/contact-time-light.svg){.only-light}
![Frictional contact, time against the size](_static/performance/contact-time-dark.svg){.only-dark}

![Frictional contact, peak memory against the size](_static/performance/contact-memory-light.svg){.only-light}
![Frictional contact, peak memory against the size](_static/performance/contact-memory-dark.svg){.only-dark}
::::

<!-- table contact -->

| | Free dofs | Setup | Forward | Backward | Range | Compilation | RAM | GPU memory |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| CPU | 972 | 27.8 ms | 104 ms | 8.22 ms | 14 % | 7.86 s | 1.08 GB | — |
| CPU | 6 936 | 134 ms | 717 ms | 50.7 ms | 9 % | 8.81 s | 1.64 GB | — |
| CPU | 52 272 | 961 ms | 82.7 s | 17.6 s | 0 % | 10.0 s | 3.63 GB | — |
| GPU | 972 | 39.3 ms | 22.4 ms | 3.22 ms | 18 % | 19.4 s | 1.33 GB | 0.11 GB |
| GPU | 6 936 | 136 ms | 86.9 ms | 11.8 ms | 20 % | 19.7 s | 1.37 GB | 0.23 GB |
| GPU | 52 272 | 889 ms | 315 ms | 159 ms | 11 % | 18.2 s | 1.70 GB | 1.22 GB |
| GPU | 172 872 | 3.28 s | 1.29 s | 602 ms | 8 % | 20.3 s | 3.18 GB | 4.03 GB |
| GPU | 405 600 | 8.40 s | 3.64 s | 1.78 s | 5 % | 20.0 s | 6.05 GB | 8.64 GB |
| GPU | 787 320 | 16.2 s | 8.84 s | 4.41 s | 8 % | 21.1 s | 10.79 GB | 17.72 GB |

CPU: the measure of 100 860 free dofs, each phase called four times at least, exceeded its budget of 900 s.
GPU: 1 354 896 free dofs ran out of GPU memory in the recorded forward phase.

<!-- end -->

* On the CPU the forward pass grows 38 times between 6 936 and 22 500 free dofs, with 7 then 8 Newton iterations.
  Beyond 1 024 contact dofs (here 867, then 1 875) the library gives up the exact solve of the contact dofs by
  Woodbury's formula: BiCGStab iterates, preconditioned by the factorization of K alone.
* The GPU solves by BiCGStab with Jacobi at every size and does not meet that step: 74 times faster than the CPU at
  52 272 free dofs, it reaches 787 320 free dofs in 29.4 s.
* The compilation takes 18 to 21 s on the GPU, about twice that of the CPU: for one call on a small model it outweighs
  the analysis.

## Factorization instead of iterations on the GPU

`preconditioner="factorization"` takes NVIDIA's cuDSS on the GPU instead of the conjugate gradient. Forward and backward
together, same campaign:

<!-- table direct -->

| Problem | Free dofs | Conjugate gradient (default) | Factorization (cuDSS) |
|---|--:|--:|--:|
| Static | 1 200 | 13.2 ms | 13.8 ms |
| Static | 7 776 | 29.0 ms | 30.8 ms |
| Static | 55 488 | 120 ms | 185 ms |
| Static | 180 000 | 451 ms | 788 ms |
| Static | 418 176 | 1.23 s | not reached |
| Transient | 1 200 | 749 ms | 162 ms |
| Transient | 7 776 | 1.98 s | 319 ms |
| Transient | 55 488 | 7.79 s | 1.18 s |
| Transient | 180 000 | 29.3 s | 8.74 s ¹ |
| Transient | 418 176 | 80.3 s | not reached |
| Contact | 972 | 25.6 ms | 22.2 ms |
| Contact | 6 936 | 98.7 ms | 86.1 ms |
| Contact | 52 272 | 475 ms | 3.26 s |
| Contact | 172 872 | 1.89 s | 13.9 s |
| Contact | 405 600 | 5.42 s | not reached |

¹ `jax.value_and_grad` in one call, minus the forward analysis: there the backward pass alone
loses the factors of its forward pass (the factors of both exceed the store of the card).

Static by cuDSS: at 418 176 free dofs its factors need 5.78 GiB, beyond the 4.00 GiB of `dj.linalg.STORE`.
Transient by cuDSS: at 418 176 free dofs its factors need 5.78 GiB, beyond the 4.00 GiB of `dj.linalg.STORE`.
Contact by cuDSS: at 405 600 free dofs its factors need 6.28 GiB, beyond the 4.00 GiB of `dj.linalg.STORE`.

<!-- end -->

* cuDSS pays off in the transient, where one factorization serves the 50 steps: 6.6 times faster than the conjugate
  gradient at 55 488 free dofs.
* For one static solve the conjugate gradient is as fast at the small sizes, 1.7 times faster at 180 000 free dofs,
  and it goes further: there the factors of cuDSS fill the store of the card (4 GiB by default) at 418 176 free dofs.
* In the contact, beyond 1 024 contact dofs, cuDSS only preconditions BiCGStab, as on the CPU: 6.9 times slower than
  the conjugate gradient at 52 272 free dofs.

## Reproduce the measures

From the root of a clone, on a quiet machine:

```bash
python bench/suite.py --cases scaling_static,scaling_modal,scaling_transient,scaling_contact \
    --calm --budget 900 --out bench/results/scaling/<date>_<commit>.json
python tools/site/performance_figures.py          # the curves and the tables of this page, from the latest campaign
```

`--devices cpu` leaves the GPU out, `--sizes 4,8` takes two sizes. The suite holds the measures on one socket, waits for
a quiet socket and GPU before each of them, and notes the load. It stops a curve at the first size that exceeds the
budget of the measure (all its calls included) or the memory, and writes the reason in the file.

Each measure is checked: the gradient against Euler's theorem (the deflection goes as 1/E, the frequencies as the square
root of E, the force of the press as E) or against finite differences for the transient, within 10⁻⁵.

<!-- table repeat -->

The same sizes measured again, 2026-12-22:

| Problem | Device | Free dofs | Largest gap of the total | Largest gap of the value |
|---|---|---|--:|--:|
| Static | CPU | 1 200, 7 776, 24 336, 55 488 | 4 % | 0 |
| Static | GPU | 1 200, 7 776, 24 336, 55 488 | 4 % | 1.4e-13 |
| Modal | CPU | 1 200, 7 776, 24 336, 55 488 | 3 % | 0 |
| Modal | GPU | 1 200, 7 776, 24 336, 55 488 | 1 % | 6.0e-12 |
| Transient | CPU | 1 200, 7 776, 24 336, 55 488 | 2 % | 0 |
| Transient | GPU | 1 200, 7 776, 24 336, 55 488 | 1 % | 1.8e-12 |
| Contact | CPU | 972, 6 936, 22 500, 52 272 | 3 % | 0 |
| Contact | GPU | 972, 6 936, 22 500, 52 272 | 3 % | 1.2e-10 |

<!-- end -->

## Other measures

These were measured earlier on the same workstation, by other scripts of `bench/`.

**Direct solvers** (28 and 29 November 2026): the factorization of one stiffness matrix. PARDISO is the default of the
CPU when MKL is installed, SuperLU otherwise; see {doc}`/solvers/index`. The machine was shared during these measures.

<!-- table factorization -->

| Matrix | Free dofs | SuperLU | PARDISO, 1 thread | PARDISO, 8 threads | cuDSS, on the GPU |
|---|--:|--:|--:|--:|--:|
| hex8 block | 14 520 | 1.73 s | 539 ms | 297 ms | 80.3 ms |
| hex8 block | 46 080 | 24.7 s | 3.37 s | 1.41 s | 254 ms |
| hex8 block | 105 840 | 170 s | 13.9 s | 4.39 s | 635 ms |
| tet4 hollow cube | 10 350 | 901 ms | 334 ms | 246 ms | 58.5 ms |
| tet4 hollow cube | 23 058 | 4.21 s | 775 ms | 389 ms | 117 ms |

<!-- end -->

**Compilation cache** (1 December 2026, beam of 1 200 free dofs): the first call of an analysis in a new process. JAX
can keep the compiled programs on disk, if you ask for it before importing JAX; the tracing in Python remains.

```bash
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
```

<!-- table cache -->

| First call | CPU | CPU, cached | GPU | GPU, cached |
|---|--:|--:|--:|--:|
| Static, value and gradient | 1.43 s | 986 ms | 2.12 s | 1.13 s |
| Transient, implicit, 50 steps | 2.51 s | 1.53 s | 5.20 s | 1.99 s |
| Transient, explicit (200 steps on the CPU, 1 000 on the GPU) | 2.37 s | 1.37 s | 4.49 s | 1.42 s |
| Design of experiments, 64 points by 16 | 2.43 s | 1.89 s | 2.62 s | 1.21 s |
| Gradient through 1 000 explicit steps | 6.27 s | 4.86 s | 6.34 s | 4.32 s |

<!-- end -->

**Explicit steps** (1 December 2026): one step of central differences on the beam, against the same scheme written by
hand in JAX with the stresses at the Gauss points.

<!-- table explicit -->

| Free dofs | CPU | CPU, by hand | GPU | GPU, by hand |
|--:|--:|--:|--:|--:|
| 1 200 | 0.404 ms | 0.258 ms | 0.0684 ms | 0.018 ms |
| 7 776 | 2.75 ms | 2.17 ms | 0.107 ms | 0.0678 ms |
| 55 488 | 13.1 ms | 7.15 ms | 0.224 ms | 0.601 ms |
| 180 000 | 34.9 ms | 21.5 ms | 0.629 ms | 2.04 ms |
| 418 176 | — | — | 1.35 ms | 4.89 ms |

<!-- end -->

On a model with linear laws the library multiplies by the cell matrices, computed once, instead of going back to the
stresses: this is what makes it faster than the loop by hand on the large models of the GPU.
