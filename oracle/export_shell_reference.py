"""Export hytwin_solver references for the shells of dyna_jax (task T04.4).

Runs in the PyTorch environment of hytwin_solver, not in the JAX one:

    PYTHONPATH=<hytwin_solver> ~/venv-gpu/bin/python oracle/export_shell_reference.py

It writes tests/data/hytwin_shell_reference.npz, read by tests/test_shells.py: the element stiffness and consistent
mass in global axes ([E, 6n, 6n], ``shells.shell_element_stiffness`` and ``shell_element_mass``: flat facet shells,
MITC4 for the quad4, the averaged and relaxed DSG3 of Krysl for the tri3, the drilling penalty), the frames ([E, 3, 3],
``shells.shell_frames``) and the loads of a unit pressure ([E, n, 3], ``shells.shell_surface_load`` cell by cell) of:

- ``quad_*``: 9 quad4 in random orientations: 3 flat rectangles, 3 flat distorted ones, 3 warped ones;
- ``tri_*``: 6 tri3 in random orientations;

each cell with its thickness, E, nu and rho; and the deflection of a clamped square plate under a uniform pressure
(``plate_w``, 8 x 8 quad4 or 8 x 8 x 2 tri3, the dense solve of hytwin's assembled matrices): side 1, thickness 0.02.
"""
from pathlib import Path

import numpy as np
import torch

from hytwin_solver.preprocess.elements import shells

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "hytwin_shell_reference.npz"


def rotation(rng):
    """A random rotation [3, 3] (the QR of a normal matrix, det = 1)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q * np.sign(np.linalg.det(q))


def matrices(points, cells, thickness, young, nu, rho):
    """(K, M, R, f) of separate cells, NumPy: the stiffness, the consistent mass, the frames, the loads of p = 1."""
    x, conn, t = (torch.as_tensor(a) for a in (points, cells, thickness))
    section = shells.isotropic_section(torch.as_tensor(young), torch.as_tensor(nu), t)
    K = shells.shell_element_stiffness(x, conn, section)
    M = shells.shell_element_mass(x, conn, torch.as_tensor(rho), t)
    R, _ = shells.shell_frames(x, conn)
    f = shells.shell_surface_load(x, conn, pressure=1.0).reshape(-1, 6)[:, :3]
    return K.numpy(), M.numpy(), R.numpy(), f.numpy()[cells]


def values(rng, n):
    return dict(thickness=rng.uniform(0.005, 0.2, n), E=rng.uniform(1e9, 2e11, n), nu=rng.uniform(0.0, 0.45, n),
                rho=rng.uniform(1e3, 8e3, n))


def plate(split):
    """The centre deflection field [81] of the clamped square plate (see the module)."""
    n, t, young, nu, p = 8, 0.02, 70e9, 0.3, 1e3
    x, y = np.meshgrid(np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, 1.0, n + 1), indexing="ij")
    points = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    a = i * (n + 1) + j
    cells = np.stack([a, a + n + 1, a + n + 2, a + 1], axis=1)
    if split:
        cells = np.concatenate([cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]])
    pts, conn = torch.as_tensor(points), torch.as_tensor(cells)
    section = shells.isotropic_section(young, nu, t)
    K_e = shells.shell_element_stiffness(pts, conn, section).numpy()
    f = shells.shell_surface_load(pts, conn, pressure=p).numpy().reshape(-1)
    K = np.zeros((f.size, f.size))
    for k, cell in zip(K_e, cells):
        dofs = (6 * cell[:, None] + np.arange(6)).ravel()
        K[np.ix_(dofs, dofs)] += k
    edge = (points[:, 0] % 1.0 == 0.0) | (points[:, 1] % 1.0 == 0.0)
    free = np.flatnonzero(np.repeat(~edge, 6))
    u = np.zeros(f.size)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    return points, cells, u.reshape(-1, 6)[:, 2]


def main() -> None:
    rng = np.random.default_rng(44)
    out = {}

    square = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
    cells = []
    for kind in ("flat", "distorted", "warped"):
        for _ in range(3):
            x = square * [rng.uniform(0.1, 0.4), rng.uniform(0.1, 0.4), 1.0]
            if kind != "flat":
                x[:, :2] += rng.uniform(-0.05, 0.05, size=(4, 2))
            if kind == "warped":
                x[:, 2] = rng.uniform(-0.05, 0.05, size=4)
            cells.append(x @ rotation(rng).T + rng.uniform(-1.0, 1.0, size=3))
    points = np.concatenate(cells)
    conn, v = np.arange(36).reshape(9, 4), values(rng, 9)
    K, M, R, f = matrices(points, conn, v["thickness"], v["E"], v["nu"], v["rho"])
    out.update(quad_points=points, quad_cells=conn, quad_K=K, quad_M=M, quad_R=R, quad_f=f,
               **{f"quad_{k}": a for k, a in v.items()})

    points = rng.uniform(-0.5, 0.5, size=(18, 3))
    conn, v = np.arange(18).reshape(6, 3), values(rng, 6)
    K, M, R, f = matrices(points, conn, v["thickness"], v["E"], v["nu"], v["rho"])
    out.update(tri_points=points, tri_cells=conn, tri_K=K, tri_M=M, tri_R=R, tri_f=f,
               **{f"tri_{k}": a for k, a in v.items()})

    for name, split in (("quad", False), ("tri", True)):
        points, conn, w = plate(split)
        out.update({"plate_points": points, f"plate_{name}_cells": conn, f"plate_{name}_w": w})
    np.savez(OUT, **out)
    print(f"wrote {OUT}: quad {out['quad_K'].shape}, tri {out['tri_K'].shape}, plate centre deflections "
          f"{out['plate_quad_w'][40]:.6e}, {out['plate_tri_w'][40]:.6e}")


if __name__ == "__main__":
    main()
