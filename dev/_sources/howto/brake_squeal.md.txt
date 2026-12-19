# How to predict brake squeal (complex eigenvalue analysis)

The complex eigenvalue analysis ({term}`CEA`) linearizes a structure about a sliding equilibrium with friction and
looks for modes of positive real part: the unstable modes that the squeal of a brake grows from.

**The steps**, each a public entry:

1. **The sliding equilibrium.** A contact with `friction=` and a moving master, `drive="rotation"` with `omega=` for
   a disc ({doc}`contact_with_friction`, {doc}`/user_guide/contact`), solved by
   {py:func}`~dyna_jax.analysis.static_analysis`.
2. **The linearization** about it: {py:func}`~dyna_jax.analysis.linearize` gives the stiffness (nonsymmetric with
   friction), the mass and the damping.
3. **The complex modes**: {py:func}`~dyna_jax.analysis.modal_analysis` with `C=` and
   `modal_settings(symmetric=False)`; a positive real part is unstable.
4. **Along the friction**: the same at each friction coefficient, or by {term}`homotopy`
   (`modal_settings(method="homotopy")`, {py:func}`~dyna_jax.reduction.homotopy_basis` for a reduced model), to follow
   and name each mode.

**The model**: the coarse disc brake of Sadet et al. (`examples/geom_usecase/sadet_brake_coarse.msh`), two pads
pressed on a disc that turns, a friction coefficient of 0.6. This function is that of the script that draws the
figure below, `tools/site/brake_image.py`:

```{literalinclude} ../../../tools/site/brake_image.py
:language: python
:pyobject: brake
```

**The analysis**, the end of the same script (about a minute on the CPU):

```{literalinclude} ../../../tools/site/brake_image.py
:language: python
:start-after: structure = brake()
:end-before: scene = dj.view.scene
:dedent: 4
```

The most unstable mode is at 15.39 kHz, with a real part of +6005 1/s (the article gives 15.38 kHz).

```{figure} /_static/brake-squeal.png
:alt: The unstable complex mode of the disc brake
:width: 70%

The mode that squeals: its displacement along the axis of the disc, amplified.
```

**Worked cases**, run and explained step by step:
{doc}`/examples/CEA_homotopique` (the disc brake of Sadet et al., by the full model, a reduced model and the
homotopy) and {doc}`/examples/CEA_temporal_comparaison` (a pin-on-disc: its CEA against its reduced
transient). The method and its derivatives: {doc}`/theory/eigenproblems`.
