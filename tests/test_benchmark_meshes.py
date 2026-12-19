"""The meshes of the benchmarks (`meshes/benchmarks.py`) and the exact frequencies of the thick plate
(`oracle/lamb_plate.py`).

Meshes: the middle nodes on the ellipses to 1e-12; the area of the membrane against pi (3.25 x 2.75 - 2 x 1) / 4 =
5.4487 m2 (quad8 12 x 8: measured -6.1e-7); the trapezoid of area 30 m2 to 1e-12; the volume of the plate; every
mesh builds (a negative Jacobian is refused); D is the expected node.
Oracle: the thin limit against Kirchhoff, the extension branch at low frequency against c_p k, the shear
frequencies by their formula, the values of the plate of 10 x 10 x 1 to 1e-4 (measured gaps in each docstring).
"""
import numpy as np
import pytest

import dyna_jax as dj
from benchmarks import elliptic_membrane, elliptic_plate, tapered_membrane
from lamb_plate import frequencies

AREA = np.pi * (3.25 * 2.75 - 2.0 * 1.0) / 4.0


def _on_ellipse(nodes, a, b):
    return np.abs((nodes[:, 0] / a) ** 2 + (nodes[:, 1] / b) ** 2 - 1.0).max()


def _volume(mesh, formulation, **options):
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=1.0, nu=0.3)
    if formulation:
        setup.elements("e", formulation=formulation, **options)
    structure = setup.build()
    return float(np.asarray(structure.cell_volume).sum())


@pytest.mark.parametrize("cell", ["quad4", "quad8", "tri3", "tri6"])
def test_the_edges_of_the_membrane_lie_on_their_ellipses(cell):
    """Every node of ``inner`` and ``outer``, the middle nodes of quad8 and tri6 included, on its ellipse: gap
    at most 1e-12 (measured: 2.2e-16). The linear cells have their corners on them
    only: reported by the same bound on the nodes of the corners (every node of a quad4 is a corner)."""
    mesh = elliptic_membrane(6, 4, cell)
    assert _on_ellipse(mesh.nodes[mesh.node_sets["inner"]], 2.0, 1.0) < 1e-12
    assert _on_ellipse(mesh.nodes[mesh.node_sets["outer"]], 3.25, 2.75) < 1e-12
    assert np.allclose(mesh.nodes[mesh.node_sets["D"]], [[2.0, 0.0, 0.0]], atol=1e-14)
    assert np.abs(mesh.nodes[mesh.node_sets["x0"], 0]).max() < 1e-14
    assert np.abs(mesh.nodes[mesh.node_sets["y0"], 1]).max() < 1e-14


def test_the_area_of_the_membrane():
    """The sum of the cell volumes over the thickness against pi (3.25 x 2.75 - 2) / 4 (the exact area of the
    quarter ring), quad8 12 x 8: relative gap -6.1e-7, bound 1e-4 (the edges of a quad8 are parabolas, not
    ellipses)."""
    assert abs(_volume(elliptic_membrane(12, 8), "plane_stress", thickness=0.1) / 0.1 / AREA - 1.0) < 1e-4


def test_the_trapezoid():
    """The tapered membrane: area 30 m2 (straight edges: exact), gap at most 1e-12; clamp and tip sets."""
    mesh = tapered_membrane(6, 4)
    assert abs(_volume(mesh, "plane_stress", thickness=1.0) - 30.0) < 1e-12
    assert np.allclose(mesh.nodes[mesh.node_sets["clamp"], 0], 0.0)
    assert np.allclose(mesh.nodes[mesh.node_sets["tip"], 0], 10.0)
    assert np.abs(mesh.nodes[mesh.node_sets["tip"], 1]).max() == pytest.approx(0.5)


def test_the_plate():
    """Volume = area x 0.6 (hex20, bound 1e-4: -9.8e-6), the sets (``top`` on z = 0.3, ``outer_mid`` on the
    outer face at z = 0), ``D`` at (2, 0, 0.3), and the build passes (no negative Jacobian)."""
    mesh = elliptic_plate(6, 4, 2)
    assert abs(_volume(mesh, None) / (0.6 * AREA) - 1.0) < 1e-4
    assert np.allclose(mesh.nodes[mesh.node_sets["top"], 2], 0.3)
    mid = mesh.nodes[mesh.node_sets["outer_mid"]]
    assert np.allclose(mid[:, 2], 0.0) and _on_ellipse(mid, 3.25, 2.75) < 1e-12 and len(mid) == 2 * 6 + 1
    assert np.allclose(mesh.nodes[mesh.node_sets["D"]], [[2.0, 0.0, 0.3]])
    assert elliptic_plate(3, 2, 1, "hex8").cells["hex8"].shape[0] == 6


def test_the_values_of_the_plate_of_10_by_10_by_1():
    """f_max 400 Hz, E = 200 GPa, nu = 0.3, rho = 8000: flexure (1,1) 45.971, (1,2) 109.857, (2,2) 168.819, (1,3)
    205.865 Hz; shear (1,0) 155.04 Hz = c_T / 20, (1,1) 219.265 Hz; extension (1,1) 370.06 Hz, to 1e-4 relative
    (measured 2.2e-5 at most, the figures being rounded), and the multiplicities (the pairs (1,2) and (2,1) give two
    equal frequencies)."""
    f = frequencies(10.0, 10.0, 1.0, 200e9, 0.3, 8000.0, 400.0)
    ct = np.sqrt(200e9 / 2.6 / 8000.0)
    for want, count in [(45.971, 1), (109.857, 2), (155.04, 2), (168.819, 1), (205.865, 2), (219.265, 1), (370.06, 1)]:
        close = np.abs(f / want - 1.0) < 1e-4
        assert close.sum() == count, (want, f[close])
    assert abs(f[3] / (ct / 20.0) - 1.0) < 1e-12
    assert np.all(np.diff(f) >= 0.0)


def test_the_references_of_the_plate_case_are_the_oracle():
    """`PLATE_EXACT` of the case (6 decimals, written down so that the registry does not run the oracle at every
    import) equals the 13 lowest frequencies of the oracle: relative gap at most 1e-6 (measured 9.5e-9: rounding)."""
    from verification.cases_nafems import PLATE_EXACT

    f = frequencies(10.0, 10.0, 1.0, 200e9, 0.3, 8000.0, 330.0)[:13]
    assert len(PLATE_EXACT) == 13
    np.testing.assert_allclose(PLATE_EXACT, f, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("a, modes", [(10.0, ((1, 1),)), (20.0, ((1, 1), (1, 2), (2, 2)))])
def test_the_thin_limit_against_kirchhoff(a, modes):
    """h = 0.1 m, a = 10 m (h / a = 0.01, the mode (1,1)) and a = 20 m (h / a = 0.005, the modes (1,1), (1,2), (2,2)):
    the flexure frequencies against Kirchhoff, w = k^2 (D / rho h)^(1/2), D = E h^3 / (12 (1 - nu^2)): relative gap
    at most 1e-3 (the shear and rotary inertia lower the exact frequency by (k h)^2 times 0.18: 3.5e-4 for (1,1) at
    h / a = 0.01, 1.4e-3 for (2,2) there, which is why that mode is taken at h / a = 0.005; measured 3.5e-4, then
    8.7e-5, 2.2e-4, 3.5e-4)."""
    E, nu, rho, h = 200e9, 0.3, 8000.0, 0.1
    D = E * h ** 3 / (12 * (1 - nu ** 2))
    kirchhoff = [(m * m + n * n) * np.pi ** 2 / a ** 2 * np.sqrt(D / (rho * h)) / (2 * np.pi) for m, n in modes]
    f = frequencies(a, a, h, E, nu, rho, 1.05 * max(kirchhoff))
    assert f.min() > 0.5 * min(kirchhoff)                          # no spurious root of round-off
    for want in kirchhoff:
        assert np.abs(f / want - 1.0).min() < 1e-3


def test_the_extension_branch_at_low_frequency():
    """The lowest extension branch for k h = 0.01 (plate 100 x 100 x 1, mode (1,1): k h = 0.044 too large; the
    mode (1,1) of a plate of side 4444 m gives k h = 0.01): w = c_p k, c_p = (E / (rho (1 - nu^2)))^(1/2), relative
    gap at most 1e-3 (measured 7.7e-7)."""
    E, nu, rho, h = 200e9, 0.3, 8000.0, 1.0
    a = np.pi * np.sqrt(2.0) / 0.01 * h
    k = np.hypot(np.pi / a, np.pi / a)
    cp = np.sqrt(E / (rho * (1 - nu ** 2)))
    f = frequencies(a, a, h, E, nu, rho, 1.5 * cp * k / (2 * np.pi))
    assert np.abs(f / (cp * k / (2 * np.pi)) - 1.0).min() < 1e-3


@pytest.mark.parametrize("a, b", [(10.0, 10.0), (10.0, 6.0)])
def test_the_shear_frequencies_by_their_formula(a, b):
    """Every horizontal-shear frequency c_T (k^2 + (j pi / h)^2)^(1/2) / 2 pi below 330 Hz is in the list (one per
    (m, n, j) with m + n >= 1), to 1e-9 (the roots are exact: measured 0, to round-off)."""
    E, nu, rho, h = 200e9, 0.3, 8000.0, 1.0
    f = frequencies(a, b, h, E, nu, rho, 330.0)
    ct = np.sqrt(E / (2 * (1 + nu)) / rho)
    for m in range(4):
        for n in range(4):
            if m + n == 0:
                continue
            want = ct * np.hypot(np.hypot(m * np.pi / a, n * np.pi / b), 0.0) / (2 * np.pi)
            if want < 330.0:
                assert np.abs(f / want - 1.0).min() < 1e-9
