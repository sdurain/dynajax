"""Export hytwin_solver references for the rotational dofs of dyna_jax (task T04.3).

Runs in the PyTorch environment of hytwin_solver, not in the JAX one:

    PYTHONPATH=<hytwin_solver> ~/venv-gpu/bin/python oracle/export_rotational_reference.py

It writes tests/data/hytwin_rotational_reference.npz, read by tests/test_rotational_dofs.py: the point mass matrices
with a diagonal inertia (``springs3d.point_mass_matrices(mass, inertia=...)``, [E, 6, 6]: m I3 on the translations,
the inertia on the rotations) and the scalar spring matrices (``scalar_spring_matrices``, [E, 2, 2]: k [[1, -1],
[-1, 1]]), the matrix of a spring between two rotation dofs of its two nodes.
"""
from pathlib import Path

import numpy as np
import torch

from hytwin_solver.preprocess.elements import springs3d

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "hytwin_rotational_reference.npz"


def main() -> None:
    rng = np.random.default_rng(11)
    mass = rng.uniform(0.1, 5.0, size=4)
    inertia = rng.uniform(1.0e-3, 2.0e-2, size=(4, 3))
    point = springs3d.point_mass_matrices(torch.as_tensor(mass), inertia=torch.as_tensor(
        np.stack([np.diag(i) for i in inertia])))
    k = rng.uniform(1.0e2, 1.0e4, size=5)
    scalar = springs3d.scalar_spring_matrices(torch.as_tensor(k))
    np.savez(OUT, mass=mass, inertia=inertia, point_mass=point.numpy(), k=k, scalar=scalar.numpy())
    print(f"wrote {OUT}: point mass {point.shape}, scalar {scalar.shape}")


if __name__ == "__main__":
    main()
