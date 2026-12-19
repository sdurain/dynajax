"""Oracle: same meshes and data as hytwin_solver (PyTorch), whose references (hex8, tet4, hex20, tet10) are exported
by oracle/export_hytwin_reference.py. K, M, frequencies and the static deflection must match to round-off."""
from pathlib import Path

import numpy as np
import pytest

import dyna_jax as dj

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module", params=["hex8", "tet4", "hex20", "tet10"])
def ref(request):
    path = DATA / f"hytwin_{request.param}_reference.npz"
    if not path.exists():
        pytest.skip("run oracle/export_hytwin_reference.py first")
    return dict(np.load(path))


def _mesh(ref):
    return dj.model.Mesh(ref["nodes"], {str(ref["cell_type"]): ref["cells"]}, {"x0": ref["x0"], "x1": ref["x1"]})


def _structure(ref, clamped):
    """The structure of the reference: its material on every cell; ``clamped``: x0 held and the tip force on x1."""
    setup = dj.model.Setup(_mesh(ref))
    setup.material("steel", E=float(ref["E"]), nu=float(ref["nu"]), rho=float(ref["rho"]))
    if clamped:
        setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
        x, y, z = (float(c) for c in ref["tip_force"])
        setup.force("tip", nodes="x1", x=x, y=y, z=z, total=True)
    return setup.build()


def _permutation(ref):
    """Our global dof of each row of the hytwin matrices (hytwin: node id from 1, component from 1)."""
    return 3 * (ref["dofs"][:, 0] - 1) + (ref["dofs"][:, 1] - 1)


def test_stiffness_and_mass_match_hytwin(ref):
    structure = _structure(ref, clamped=False)                            # nothing held: all dofs
    K = np.asarray(structure.stiffness().todense())
    M = np.asarray(structure.mass().todense())
    p = _permutation(ref)
    assert np.abs(K[np.ix_(p, p)] - ref["K"]).max() <= 1e-12 * np.abs(ref["K"]).max()
    assert np.abs(M[np.ix_(p, p)] - ref["M"]).max() <= 1e-12 * np.abs(ref["M"]).max()


def test_frequencies_and_static_deflection_match_hytwin(ref):
    structure = _structure(ref, clamped=True)
    K, M = structure.stiffness(), structure.mass()
    freqs = np.asarray(dj.analysis.modal_analysis(K, M, len(ref["freqs"])).frequencies)
    np.testing.assert_allclose(freqs, ref["freqs"], rtol=1e-9)

    u = np.asarray(structure.dofmap.expand(dj.linalg.factorize(K).solve(structure.load()))).reshape(-1)
    u_ref = np.zeros_like(u)
    u_ref[_permutation(ref)] = ref["u"]
    assert np.abs(u - u_ref).max() <= 1e-10 * np.abs(u_ref).max()
