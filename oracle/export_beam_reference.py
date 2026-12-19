"""Export hytwin_solver references for the beams of dyna_jax (task T04.6).

Runs in the PyTorch environment of hytwin_solver, not in the JAX one:

    PYTHONPATH=<hytwin_solver> ~/venv-gpu/bin/python oracle/export_beam_reference.py

It writes tests/data/hytwin_beam_reference.npz, read by tests/test_beams_trusses.py: the element stiffness and
consistent mass in global axes ([E, 12, 12], ``beam3d.beam_matrices``: Timoshenko with interdependent interpolation,
or Euler-Bernoulli without shear area) of three sets of two-node beams, each with its points, cells, orientations and
section values (the shear factors k of dyna_jax, the shear areas k A of hytwin):

- ``random_*``: 6 beams of random nodes, orientations and sections, Timoshenko (``random_K``, ``random_M``) and
  Euler-Bernoulli (``random_K_eb``, ``random_M_eb``);
- ``frame_*``: a 3D frame of 4 columns and 4 top beams (8 cells), Timoshenko;
- ``thick_*``: a thick inclined cantilever of 10 cells (slenderness L / h about 3 per cell), Timoshenko.
"""
from pathlib import Path

import numpy as np
import torch

from hytwin_solver.preprocess.elements import beam3d

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "hytwin_beam_reference.npz"
#: The material of every set: E, nu, rho (G = E / (2 (1 + nu)), as dyna_jax computes it).
E, NU, RHO = 210e9, 0.3, 7850.0


def matrices(points, cells, orientation, area, iy, iz, torsion, ky=None, kz=None):
    """``beam3d.beam_matrices`` (K, M) [E, 12, 12] as NumPy, the shear factors ``ky``, ``kz`` (None: Euler-Bernoulli)
    given to hytwin as the shear areas k A."""
    section = beam3d.BeamSection(area=torch.as_tensor(area), iy=torch.as_tensor(iy), iz=torch.as_tensor(iz),
                                 torsion=torch.as_tensor(torsion),
                                 shear_y=None if ky is None else torch.as_tensor(ky * area),
                                 shear_z=None if kz is None else torch.as_tensor(kz * area))
    K, M = beam3d.beam_matrices(torch.as_tensor(points), torch.as_tensor(cells), torch.as_tensor(orientation),
                                E, E / (2.0 * (1.0 + NU)), RHO, section)
    return K.numpy(), M.numpy()


def main() -> None:
    rng = np.random.default_rng(46)
    out = {"E": E, "nu": NU, "rho": RHO}

    # 6 random beams: nodes in a box, an orientation not parallel to the axis, sections of a few centimetres
    points = rng.uniform(-1.0, 1.0, size=(12, 3))
    cells = np.arange(12).reshape(6, 2)
    orientation = rng.normal(size=(6, 3))
    area = rng.uniform(2e-4, 4e-3, size=6)
    iy, iz = rng.uniform(1e-8, 2e-6, size=6), rng.uniform(1e-8, 2e-6, size=6)
    torsion = rng.uniform(1e-8, 1e-6, size=6)
    ky, kz = rng.uniform(0.5, 0.9, size=6), rng.uniform(0.5, 0.9, size=6)
    K, M = matrices(points, cells, orientation, area, iy, iz, torsion, ky, kz)
    K_eb, M_eb = matrices(points, cells, orientation, area, iy, iz, torsion)
    out.update(random_points=points, random_cells=cells, random_orientation=orientation, random_area=area,
               random_iy=iy, random_iz=iz, random_torsion=torsion, random_ky=ky, random_kz=kz, random_K=K,
               random_M=M, random_K_eb=K_eb, random_M_eb=M_eb)

    # a 3D frame: 4 columns of 3 m on a square of 4 m x 3 m, then 4 top beams; columns oriented by x, beams by z
    base = np.array([[0.0, 0, 0], [4.0, 0, 0], [4.0, 3.0, 0], [0.0, 3.0, 0]])
    points = np.concatenate([base, base + [0.0, 0.0, 3.0]])
    cells = np.array([[0, 4], [1, 5], [2, 6], [3, 7], [4, 5], [5, 6], [6, 7], [7, 4]])
    orientation = np.array([[1.0, 0, 0]] * 4 + [[0.0, 0, 1]] * 4)
    section = dict(area=5.3e-3, iy=8.4e-5, iz=3.1e-5, torsion=1.2e-6, ky=0.6, kz=0.4)
    K, M = matrices(points, cells, orientation, *(np.full(8, section[k]) for k in ("area", "iy", "iz", "torsion")),
                    np.full(8, section["ky"]), np.full(8, section["kz"]))
    out.update(frame_points=points, frame_cells=cells, frame_orientation=orientation, frame_K=K, frame_M=M,
               **{f"frame_{k}": v for k, v in section.items()})

    # a thick cantilever along an inclined axis: 10 cells of 0.1 m, a square section of 0.08 m (L / h = 1.25 per cell)
    axis = np.array([1.0, 2.0, 2.0]) / 3.0
    points = np.outer(np.linspace(0.0, 1.0, 11), axis)
    cells = np.stack([np.arange(10), np.arange(1, 11)], axis=1)
    h = 0.08
    section = dict(area=h * h, iy=h ** 4 / 12, iz=h ** 4 / 12, torsion=0.1406 * h ** 4, ky=5.0 / 6.0, kz=5.0 / 6.0)
    orientation = np.array([0.0, 0.0, 1.0])
    K, M = matrices(points, cells, np.tile(orientation, (10, 1)),
                    *(np.full(10, section[k]) for k in ("area", "iy", "iz", "torsion")),
                    np.full(10, section["ky"]), np.full(10, section["kz"]))
    out.update(thick_points=points, thick_cells=cells, thick_orientation=orientation, thick_K=K, thick_M=M,
               **{f"thick_{k}": v for k, v in section.items()})
    np.savez(OUT, **out)
    print(f"wrote {OUT}: random {out['random_K'].shape}, frame {out['frame_K'].shape}, thick {out['thick_K'].shape}")


if __name__ == "__main__":
    main()
