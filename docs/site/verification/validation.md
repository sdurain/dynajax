# Validation: does the model describe the real structure?

Validation compares the predictions of a model with measurements on the physical system it represents, within the
uncertainty of both {footcite}`oberkampf2010,asme2006vv10`. It answers a question about a *model* (its geometry,
its laws, its boundary conditions, its contact and damping assumptions), not about the code that solves it: a
verified solver can still carry a wrong model, and only a test on the real structure shows it.

## Status: no comparison with a physical test exists yet

As of December 2026, **the repository holds no comparison of a DynaJAX result with an experimental measurement.**
No test, no case of the verification suite, no notebook and no benchmark reads a measured curve and sets it against a
computed one. Every comparison quoted on these pages is a verification: against a closed form, a published
benchmark, or another code (ANSYS matrices, SciPy, Abaqus simulations, TensorMesh, hytwin_solver, the author's
earlier PyTorch finite-element solver, and the code of the pin-disc friction bench of the author's PhD thesis):
{doc}`/verification/verification`.

Three things can look like a validation and are not one:

* **The pin-disc bench.** Its deck (`HYTWIN_PINDISC`) models a real friction bench, but its references
  (`HYTWIN_PINDISC_REFERENCE`) are the results of the thesis code and of ANSYS on the same deck: the agreement of
  the frequencies, of the complex eigenvalues and of the squeal transient is a comparison between codes.
* **The bolted specimens of Studer and Taras** (the use case `static_bolt`, P. Studer and A. Taras, *Data in Brief*
  53 (2024) 110127). DynaJAX's force-displacement curve is compared with the curve that Abaqus *simulated* for the same
  specimen, never with the curve measured in the laboratory, although both ship with the use case.
* **The "measurements" of earlier inverse-problem notebooks** (the hybrid twin, the constitutive-relation error,
  the neural field of moduli; not part of this release): they were computed by a model and perturbed by noise, and
  the notebooks said so. They verified an identification method on data whose truth is known; they
  validated no model.

## Experimental datasets read by the slow tests

Some experimental datasets are kept outside the repository. The slow tests reach them through the environment
variable `HYTWIN_USECASES` (a folder holding `static_bolt/` and `structural_dynamic/`), which
`tools/check.sh --full` reads from `~/.config/dyna_jax/env`. None of these measurements is compared with
DynaJAX today; the table says what each is and how far DynaJAX goes with it.

| Data (inside the folder of its variable) | Kind | Variable | What DynaJAX does with it |
|---|---|---|---|
| `static_bolt/01_Force_Displacement.zip`: the `*_EXP.csv` curves of the ETH tests | measured force-displacement curves of the bolted specimens | `HYTWIN_USECASES` | nothing: only the simulated curves `*_SIM.csv` are read |
| `static_bolt/03_DIC_Data.zip` | measured displacement fields (digital image correlation) | `HYTWIN_USECASES` | nothing |
| `static_bolt/02_Material.zip` | the material curve of the article | `HYTWIN_USECASES` | read by the Abaqus reader, checked against the CSV of the article (`tests/exchange/test_abaqus_setup.py`) |
| `structural_dynamic/p4fg6snh3r-1.zip`: the Orion beam | measured frequency responses of a jointed beam, UNV files | `HYTWIN_USECASES` | the UNV geometry is read (`tests/exchange/test_unv_acceptance.py::test_ex2_real_unv`); no response is compared |
| `choc_test/7758683.zip` | impact-hammer test of an aluminium 6082 plate | none | nothing |

## What a validation would need

A validation of DynaJAX on one of these datasets would add, in the repository and run by a test or a case of the
suite:

1. the model of the specimen, built from its drawing or its deck, with the uncertain inputs named (moduli, contact
   stiffness, bolt preload, damping) as named values, so that a design of experiments or a gradient can propagate
   them;
2. the measured quantity read from the dataset with its uncertainty (the scatter between repeated tests, the noise
   of the sensors);
3. a validation metric fixed before the comparison (a band on the force at given displacements, a gap in frequency
   and in modal assurance per mode), and the figure it gives;
4. the comparison run and reported, like the verification suite, with its date, its commit and its machine.

The differentiable chain of DynaJAX (gradients of a misfit in every named value) also makes it possible to
*calibrate* a model on such data; a calibrated model is validated only on measurements that took no part in its
calibration.

```{footbibliography}
```
