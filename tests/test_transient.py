"""Modal projection of a finite-element model and the transient analysis of its reduced model against SciPy
references (the reduced console of ``integrators.Diffrax(K, M)`` before task TR1, decision
``docs/decisions/2026-12-04-one-transient.md``: the chain of `dj.reduction` and `analysis.transient_analysis`)."""
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

import dyna_jax as dj
from box import box
from dyna_jax.reduction import reduce
from helpers import STEEL, clamped_beam

#: Rayleigh's damping of the console of `test_all_modes_match_full_state_space_reference`.
RAYLEIGH = {"mass": 5.0, "stiffness": 2e-6}


@pytest.fixture(scope="module")
def small():
    _, structure = clamped_beam(nx=2, ny=1, nz=1, lx=0.3, ly=0.05, lz=0.08)
    return structure.stiffness(), structure.mass(), structure.load()


def test_reduced_matrices_on_the_modes(small):
    K, M, load = small
    modal = dj.analysis.modal_analysis(K, M, 8)
    np.testing.assert_allclose(reduce(modal.modes, K), jnp.diag(modal.eigenvalues),
                               atol=1e-9 * float(modal.eigenvalues[-1]))
    np.testing.assert_allclose(reduce(modal.modes, M), jnp.eye(8), atol=1e-12)
    np.testing.assert_allclose(reduce(modal.modes, load), modal.modes.T @ load, rtol=1e-14)


class Console(NamedTuple):
    """The console of `test_all_modes_match_full_state_space_reference`: the structure, its reduced model on all its
    modes, the path (11 instants over 2e-4 s, the ramp -1000 t / 1e-4 N as a function of time) and the free dofs of the
    exponential of its full state space at the instants ``expected`` [11, 24]."""

    structure: Any
    reduced: Any
    path: dict
    expected: np.ndarray

    def gap(self, run) -> float:
        """The largest difference of the free dofs of a run to ``expected``, relative to its largest value."""
        actual = np.asarray(jax.vmap(self.structure.dofmap.restrict)(run.displacement))
        return float(np.abs(actual - self.expected).max() / np.abs(self.expected).max())


def console() -> Console:
    """The console of `clamped_beam` (2 x 1 x 1 hex8, 24 free dofs) with Rayleigh's damping 5 M + 2e-6 K, reduced on
    all its modes (``scipy.linalg.eigh`` of the dense K and M) by `reduction.reduce` (every node kept), under its tip
    force as a function of time, a ramp -1000 t / 1e-4 N, over 2e-4 s (11 instants), and its reference: the exponential
    of the full state space with the ramp (``scipy.linalg.expm``)."""
    mesh = box(2, 1, 1, 0.3, 0.05, 0.08)
    setup = dj.model.Setup(mesh)
    setup.material("steel", **STEEL)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    setup.damping(**RAYLEIGH)
    structure = setup.build()
    K, M, load = structure.stiffness(), structure.mass(), structure.load()
    Kd, Md = np.asarray(K.todense()), np.asarray(M.todense())
    _, modes = scipy.linalg.eigh(Kd, Md)
    reduced = reduce(modes, structure, keep="all")
    times = jnp.linspace(0.0, 2e-4, 11)
    n = K.shape[0]
    A = np.zeros((2 * n + 2, 2 * n + 2))
    A[:n, n:2 * n] = np.eye(n)
    A[n:2 * n, :n] = -np.linalg.solve(Md, Kd)
    A[n:2 * n, n:2 * n] = -np.linalg.solve(Md, RAYLEIGH["mass"] * Md + RAYLEIGH["stiffness"] * Kd)
    A[n:2 * n, -1] = np.linalg.solve(Md, load) / 1e-4
    A[-1, -2] = 1.0
    y0 = np.zeros(2 * n + 2)
    y0[-2] = 1.0
    expected = np.stack([(scipy.linalg.expm(float(t) * A) @ y0)[:n] for t in times])
    return Console(structure, reduced, {"time": times, "tip.z": ramp}, expected)


def ramp(t):
    """The tip force of `console`, -1000 t / 1e-4 N."""
    return -1000.0 * t / 1e-4


def test_all_modes_match_full_state_space_reference():
    """The console of `console` (24 free dofs, reduced on all its modes, Rayleigh 5 M + 2e-6 K, the ramp of its tip
    force as a function of time) by generalized-alpha (rho_inf 1, 200 substeps): its free dofs against the
    exponential of the full state space with the ramp (``scipy.linalg.expm``), relative to the largest displacement:
    1e-6 (measured 1.0e-7, the period error (omega h)^2 / 12 of the trapezoidal rule; before TR1, Tsit5 at rtol 1e-10
    on the reduced matrices, to the same tolerance 1e-7; Tsit5 on the reduced model itself since TR2:
    ``test_reduced_adaptive.py``)."""
    case = console()
    run = dj.analysis.transient_analysis(case.reduced, None, case.path,
                                         settings=dj.analysis.transient_settings(rho_inf=1.0, substeps=200))
    gap = case.gap(run)
    print("all modes against expm:", gap)
    assert gap < 1e-6
