"""Assembly: degree-of-freedom numbering, Dirichlet elimination, scatter into a fixed pattern.

The loads are declared in a ``model.Setup`` (``Setup.force``, ``Setup.pressure``, ``Setup.gravity``) and assembled
by ``Structure.load``.
"""
from dyna_jax.assembly.assembler import Assembler
from dyna_jax.assembly.dofs import COMPONENTS, DofMap

__all__ = ["Assembler", "COMPONENTS", "DofMap"]
