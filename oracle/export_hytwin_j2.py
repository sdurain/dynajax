"""Export the J2 plasticity of hytwin (``hytwin.materials.j2.j2_step``, linear isotropic hardening) on random strain
paths, the oracle of ``tests/test_j2_law.py`` (task T03.1).

Runs in the PyTorch environment, not in the JAX one (this script imports no dyna_jax):

    PYTHONPATH=~/hytwin ~/venv-gpu/bin/python oracle/export_hytwin_j2.py

It writes ``tests/data/hytwin_j2_reference.npz``: ``increments`` [steps, paths, 6], the strain increments in hytwin's
Voigt notation ([xx, yy, zz, yz, xz, xy], engineering shear strains gamma = 2 eps_ij); after each step ``stress``
[steps, paths, 6], ``plastic_strain`` [steps, paths, 6] (engineering shears too) and ``equivalent`` [steps, paths]
(the accumulated plastic strain p); ``tangent`` [paths, 6, 6], the consistent tangent of the last step
(d stress / d strain in the same Voigt notation); and the parameters ``E``, ``nu``, ``yield_stress``, ``hardening``.
hytwin iterates its local Newton to a relative 1e-12 (its ``tol``), also for a linear hardening.
"""
from pathlib import Path

import numpy as np
import torch

from hytwin.materials import j2

PATHS, STEPS = 50, 20
E, NU, YIELD_STRESS, HARDENING = 200e3, 0.3, 250.0, 2000.0
SEED = 20261204
OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "hytwin_j2_reference.npz"


def increments(rng) -> np.ndarray:
    """[STEPS, PATHS, 6] engineering strain increments: a drift per path (a random direction, of norm 3e-4 per step)
    and a random part (of mean norm about 6e-4), so that the paths load past the yield, unload and reverse: 714
    plastic steps of 1000 with the seed below."""
    drift = rng.normal(size=(1, PATHS, 6))
    drift /= np.linalg.norm(drift, axis=-1, keepdims=True)
    noise = rng.normal(size=(STEPS, PATHS, 6)) / np.sqrt(6.0)
    return 1e-3 * (0.3 * drift + 0.6 * noise)


def main() -> None:
    rng = np.random.default_rng(SEED)
    steps = increments(rng)
    params = {"E": E, "nu": NU, "sigma_y0": YIELD_STRESS, "H": HARDENING}
    state = j2.j2_init_state(PATHS, dtype=torch.float64)
    stress, plastic, equivalent = [], [], []
    for d in steps:
        _, state, tangent = j2.j2_step(torch.as_tensor(d, dtype=torch.float64), state, params, law="linear",
                                       hypothesis="3d", tol=1e-12)
        stress.append(state.stress.numpy().copy())
        plastic.append(state.eps_p.numpy().copy())
        equivalent.append(state.p.numpy().copy())
    np.savez_compressed(OUT, increments=steps, stress=np.stack(stress), plastic_strain=np.stack(plastic),
                        equivalent=np.stack(equivalent), tangent=tangent.numpy(), E=E, nu=NU,
                        yield_stress=YIELD_STRESS, hardening=HARDENING)
    plastic_steps = int((np.diff(np.concatenate([np.zeros((1, PATHS)), np.stack(equivalent)]), axis=0) > 0).sum())
    print(f"{OUT}: {PATHS} paths of {STEPS} steps, {plastic_steps} plastic steps, "
          f"p max {np.max(equivalent):.4g}, {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
