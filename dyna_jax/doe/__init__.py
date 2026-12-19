"""Design of experiments: draw the points, evaluate a model at all of them, keep, export.

The chain is made of separate blocks, each with one entry::

    space = {"E": (190e9, 230e9), "rho": dj.doe.Normal(7850.0, 100.0)}   # laws of the parameters
    design = dj.doe.lhs(space, 64, key=0)                                 # points (Design)
    results = dj.doe.run(model, design, outputs={...}, gradients=True)    # evaluation (Results)
    dj.doe.export(results, "study.npz")                                   # files; dj.doe.load reads back

Design methods only draw points (Latin hypercube today; others will give a `Design` too); `run`,
`Results`, `export` and `load` serve every method. `run` evaluates batches of points with
``jit(vmap(...))``, keeps only the chosen outputs, and can write them to disk as it goes.
"""
from dyna_jax.doe.distributions import LogNormal, Normal, Uniform
from dyna_jax.doe.evaluate import run
from dyna_jax.doe.export import export, load
from dyna_jax.doe.lhs import Design, lhs
from dyna_jax.doe.results import Results
from dyna_jax.doe.select import Select

__all__ = ["Design", "LogNormal", "Normal", "Results", "Select", "Uniform", "export", "lhs", "load", "run"]
