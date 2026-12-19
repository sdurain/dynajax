"""dyna_jax: a small differentiable solver for linear structural dynamics, written in JAX.

Layout
------
exchange/   reading meshes from finite-element files (Nastran, Abaqus, Ansys, UNV, gmsh/meshio); the scene
            of the viewer and its VTKHDF file for ParaView (h5py imported inside write_scene, read_scene)
elements/   reference elements and element energies (stiffness and mass by automatic differentiation)
assembly/   degrees of freedom, Dirichlet elimination, fixed sparse pattern
model/      `Mesh` (host-side container, no mesher), `ProductTree`, `Setup` (the declarations of a
            model, every number a named value) and `Structure` (setup.build()): K, M (consistent or
            lumped) and the load as functions of the named values
linalg/     sparse matrices, sparse direct solves (SciPy SuperLU through callbacks) and eigenvalues,
            all differentiable to any order in JAX
analysis/   modal analysis; static equilibrium of a structure (imposed displacements, reactions), by
            Newton-CG of optimistix and lineax
reduction/   projection of matrices and loads on a basis (modes)
integrators/ structural adapter to Diffrax: adaptive time integration and adjoints
doe/        design of experiments: Latin hypercube points, evaluation of a model by jit(vmap) batches,
            choice of outputs, results kept in memory or on disk, export
view/       the viewer (pyvista, in the notebooks), filled by the viewer plan; pyvista, vtk, h5py and trame
            are imported inside its functions, never by ``import dyna_jax``

Importing the package switches JAX to 64-bit floats: structural matrices are badly scaled (stiffness
around 1e11, mass around 1e3) and float32 is not accurate enough for them.

Messages: each module writes its steps (INFO) and their details (DEBUG) to the standard ``logging``
logger of its own name, under ``dyna_jax``, which only holds a ``NullHandler``: nothing is shown until
the application configures logging, or calls ``dyna_jax.log()`` (``"quiet"``, ``"normal"``, ``"detailed"``, a file
in option), which shows them as short readable blocks and sets this logger only, not JAX's (decisions
``docs/decisions/2026-11-18-messages-by-standard-logging.md``, ``2026-12-15-log-command.md``).
"""
import logging as _logging

import jax as _jax

_jax.config.update("jax_enable_x64", True)
_logging.getLogger(__name__).addHandler(_logging.NullHandler())

from dyna_jax._messages import log  # noqa: E402
from dyna_jax import (  # noqa: E402
    _version, analysis, assembly, doe, elements, exchange, integrators, linalg, model, reduction, view,
)

__all__ = ["analysis", "assembly", "doe", "elements", "exchange", "integrators", "linalg", "log", "model",
           "reduction", "view"]
__version__ = _version.__version__
