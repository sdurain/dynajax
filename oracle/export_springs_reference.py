"""Export hytwin_solver references for the springs and point masses of dyna_jax (task T04.2).

Runs in the PyTorch environment of hytwin_solver, not in the JAX one:

    PYTHONPATH=<hytwin_solver> ~/venv-gpu/bin/python oracle/export_springs_reference.py

It writes tests/data/hytwin_springs_reference.npz, read by tests/test_springs_masses.py: the translation block of the
axial spring matrices (``springs3d.axial_spring_matrices``, [E, 6, 6]) of inclined springs, the scalar spring
matrices (``scalar_spring_matrices``, [E, 2, 2]: k [[1, -1], [-1, 1]], the spring along one axis) and the point mass
matrices (``point_mass_matrices``, translation block [E, 3, 3]).
"""
from pathlib import Path

import numpy as np
import torch

from hytwin_solver.preprocess.elements import springs3d

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "hytwin_springs_reference.npz"


def main() -> None:
    rng = np.random.default_rng(7)
    points = rng.uniform(-1.0, 1.0, size=(10, 3))                 # 5 inclined springs between random nodes
    cells = np.arange(10).reshape(5, 2)
    k = rng.uniform(1.0e2, 1.0e4, size=5)
    axial = springs3d.axial_spring_matrices(torch.as_tensor(points), torch.as_tensor(cells), torch.as_tensor(k))
    scalar = springs3d.scalar_spring_matrices(torch.as_tensor(k))
    mass = rng.uniform(0.1, 5.0, size=4)
    point = springs3d.point_mass_matrices(torch.as_tensor(mass))
    np.savez(OUT, points=points, cells=cells, k=k, axial=axial.numpy(), scalar=scalar.numpy(), mass=mass,
             point_mass=point.numpy()[:, :3, :3])
    print(f"wrote {OUT}: axial {axial.shape}, scalar {scalar.shape}, point mass {point.shape}")


if __name__ == "__main__":
    main()
