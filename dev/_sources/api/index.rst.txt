.. _api:

API reference
=============

The reference is generated from the docstrings of the public names: the ``__all__`` of the ten packages of
``dyna_jax``. A name absent from these pages is private and may change without notice. Each page links to the
source code of the name and to the examples that use it.

The convention is ``import dyna_jax as dj``: ``dj.model.Setup``, ``dj.analysis.static_analysis``. Importing
``dyna_jax`` switches JAX to 64-bit floats.

.. toctree::
   :maxdepth: 1

   model
   analysis
   reduction
   linalg
   assembly
   elements
   exchange
   doe
   view
   integrators
   transformations
