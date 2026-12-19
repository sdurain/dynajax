"""The files of ``cache=`` of the two costly steps of a reduction, ``analysis.modal_analysis(K, M, n, cache=path)``
and ``reduction.static_basis(structure, what, cache=path)`` (task RB1, decision
``docs/decisions/2026-12-03-reduction-basis.md``; the mechanics of task E4, decision ``2026-12-02-reduced-cache.md``,
in `reduction._cache`), and ``backend=`` of the static basis.

The model: the two blocks of ``test_reduced_model`` (a block pressed by its top and pulled along its side onto a
wider block held by its bottom, the contact "touch" with friction, a drive and a gap field), with a pressure, a
gravity, a damping per block and an initial velocity of the bottom of the upper block. The references are independent
of the files:

* the step computed without ``cache=``: its arrays bit for bit, and the reduced model of the chain (its operators,
  its static and a short transient) bit for bit;
* another process: it builds the structure again, reads the files written here, and its reduced model, static and
  transient equal those of this process bit for bit;
* a structure built again from a setup of other live values (friction, descent, drive, gap, initial velocity): the
  files are read (K, M, G and F do not hold these values), and the reduced model of that structure takes them (the
  trap of the pickle of notebook 13, a reduced model that kept the structure of its build, is gone: the files hold
  arrays, `reduction.reduce` takes the structure given).
"""
import dataclasses
import io
import json
import logging
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dyna_jax as dj
from box import box
from dyna_jax.linalg import backends
from dyna_jax.reduction import _cache
from helpers import stack

#: on the CPU (the factorization of the full model) also with DYNA_JAX_GPU=1 (conftest)
pytestmark = pytest.mark.usefixtures("on_the_cpu")
ROOT = Path(__file__).resolve().parents[1]
TIME = jnp.linspace(0.0, 0.02, 11)
OPERATORS = ("_stiffness", "_mass", "_damping", "_rows", "_loads", "_inertia", "_damped", "_kept", "_momenta")
MODAL, STATIC = "dyna_jax.analysis.modal", "dyna_jax.reduction.basis"


def raises(error, text):
    return pytest.raises(error, match=re.escape(text))


def blocks(*, friction=0.3, press=-1e-3, drive=(1.0, 2.0, 0.0), ramp=2e-4, seed=0.0, E=500.0, rho=2.0, soft=2.0,
           press_nodes="upper_z1", push=False, scale=1.0):
    """``(setup, structure)``: the upper block (1 x 0.6 x 0.4, 3 x 2 x 2 hex8, "upper": E ``E``, nu 0.25, rho ``rho``)
    pressed by ``press`` by its top ("press", on ``press_nodes``) and pulled along its side ("pull") onto the lower
    block (1.2 x 0.8 x 0.3, 4 x 3 x 2 hex8, "lower": E 1000, nu 0.3, rho 1) held by its bottom ("base"); a pressure
    ("rain") on the side of the lower block, a gravity ("weight"), a damping per block in its material (that of
    "lower" of mass ``soft``); the contact "touch" of the bottom of the upper block on the top of the lower one
    (``friction``, ``drive``, a gap growing along the nodes to ``ramp``); the initial velocity "seed" of the bottom of
    the upper block (z ``seed``). ``press_nodes="part"``: the top of the upper block but its last node; ``push``: one
    more force ("push", on the side y1 of the upper block); ``scale``: the coordinates of the nodes scaled."""
    lower = box(4, 3, 2, 1.2, 0.8, 0.3, origin=(-0.1, -0.1, -0.3))
    upper = box(3, 2, 2, 1.0, 0.6, 0.4)
    mesh = stack(lower, upper)
    if scale != 1.0:
        mesh = dataclasses.replace(mesh, nodes=mesh.nodes * scale)
    if press_nodes == "part":
        press_nodes = mesh.node_sets["upper_z1"][:-1]
    split = lower.n_cells
    setup = dj.model.Setup(mesh)
    setup.material("lower", E=1000.0, nu=0.3, rho=1.0, damping_mass=soft, damping_stiffness=1e-3)
    setup.assign("lower", cells=np.arange(split))
    setup.material("upper", E=E, nu=0.25, rho=rho, damping_mass=0.5, damping_stiffness=4e-3)
    setup.assign("upper", cells=np.arange(split, mesh.n_cells))
    setup.displacement("base", nodes="lower_z0", x=0.0, y=0.0, z=0.0)
    setup.displacement("press", nodes=press_nodes, x=0.0, y=0.0, z=press)
    setup.force("pull", nodes="upper_x1", x=0.05, y=0.02, total=True)
    if push:
        setup.force("push", nodes="upper_y1", y=-0.01, total=True)
    setup.pressure("rain", facets="lower_y0", p=0.02)
    setup.gravity("weight", z=-0.05)
    setup.contact("touch", slave="upper_z0", master="lower_z1", friction=friction, drive=drive,
                  gap=np.linspace(0.0, ramp, mesh.n_nodes))
    setup.initial_velocity("seed", "upper_z0", x=0.0, y=0.0, z=seed)
    return setup, setup.build()


def steps(structure, folder, *, modes=6, what=("touch", "loads"), backend=None):
    """``(modal, static)`` of ``structure`` with their files ``folder/modes.npz`` and ``folder/static.npz`` (None: no
    file)."""
    K, M = structure.stiffness(), structure.mass()
    modal = dj.analysis.modal_analysis(K, M, modes, cache=None if folder is None else folder / "modes.npz")
    static = dj.reduction.static_basis(structure, list(what), cache=None if folder is None else folder / "static.npz",
                                       backend=backend)
    return modal, static


def reduced_of(structure, modal, static):
    """The reduced model of the chain: the modes and the static basis, orthonormal in K, every node kept."""
    basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=structure.stiffness())
    return dj.reduction.reduce(basis, structure, keep="all")


def arrays(modal, static) -> dict:
    """The arrays of the two steps (NumPy)."""
    out = {f"modal {name}": np.asarray(value) for name, value in modal._asdict().items() if value is not None}
    out["static"] = np.asarray(static)
    return out


def operators(reduced) -> dict:
    """The operators of a reduced model (NumPy), the blocks of its liftings."""
    out = {name: np.asarray(getattr(reduced, name)) for name in OPERATORS if getattr(reduced, name) is not None}
    out.update({f"_lifted{i}": np.asarray(a) for i, a in enumerate(reduced._lifted or ()) if a is not None})
    return out


def equal(left: dict, right: dict) -> None:
    """The same arrays, bit for bit."""
    assert sorted(left) == sorted(right)
    for name in left:
        np.testing.assert_array_equal(left[name], right[name], err_msg=name)


def outputs(reduced, values=None, *, transient: bool = True) -> dict:
    """The static of ``reduced`` at ``values`` and (``transient``) its transient from rest over `TIME` (NumPy)."""
    static = dj.analysis.static_analysis(reduced, values)
    out = {"static u": np.asarray(static.displacement), "static force": np.asarray(static.contact.force)}
    if transient:
        motion = dj.analysis.transient_analysis(reduced, values, {"time": TIME})
        out.update({"transient u": np.asarray(motion.displacement),
                    "transient force": np.asarray(motion.contact.force)})
    return out


def messages(caplog, logger) -> list:
    return [r.getMessage() for r in caplog.records if r.name == logger]


def read(caplog, logger) -> bool:
    """Whether the last call of the step of ``logger`` read its file."""
    return any(" read from " in m for m in messages(caplog, logger))


# --------------------------------------------------------------------------------------- written and read back
def test_the_files_are_read_back_bit_for_bit(tmp_path, caplog):
    """Written (an INFO says that the file did not exist and that it is written, with its size: 14.6 kB for the 6
    modes, 78.6 kB for the 46 static columns), then read (an INFO "read from"): the modes and the static basis equal
    those computed without ``cache=`` bit for bit, and so does the reduced model of the chain (its operators), its
    static and its transient (10 steps)."""
    _, structure = blocks()
    with caplog.at_level(logging.INFO):
        written = steps(structure, tmp_path)
    for logger, step, file in ((MODAL, "modes", "modes.npz"), (STATIC, "columns", "static.npz")):
        said = messages(caplog, logger)
        assert f"{'modal analysis' if logger == MODAL else 'static basis'}: {tmp_path / file} does not exist: the " \
               f"{step} are computed, then written there" in said, said
        assert any(m.startswith(f"{'modal analysis' if logger == MODAL else 'static basis'}: written to "
                                f"{tmp_path / file}") for m in said), said
    assert (tmp_path / "modes.npz").stat().st_size < 20e3 and (tmp_path / "static.npz").stat().st_size < 120e3
    with caplog.at_level(logging.INFO):
        caplog.clear()
        loaded = steps(structure, tmp_path)
    assert read(caplog, MODAL) and read(caplog, STATIC)
    fresh = steps(structure, None)
    equal(arrays(*loaded), arrays(*fresh))
    equal(arrays(*written), arrays(*fresh))
    assert loaded[1].sources == fresh[1].sources and loaded[1].constraint == fresh[1].constraint
    reduced, again = reduced_of(structure, *loaded), reduced_of(structure, *fresh)
    equal(operators(reduced), operators(again))
    equal(outputs(reduced), outputs(again))


SCRIPT = r"""
import json, logging, sys
from pathlib import Path
import numpy as np
from test_reduced_cache import arrays, blocks, operators, outputs, reduced_of, steps
records = []
logging.basicConfig(level=logging.WARNING)
for name in ("dyna_jax.analysis.modal", "dyna_jax.reduction.basis"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.addHandler(type("H", (logging.Handler,), {"emit": lambda self, r: records.append(r.getMessage())})())
_, structure = blocks()
loaded = steps(structure, Path(sys.argv[1]))
reduced = reduced_of(structure, *loaded)
np.savez(sys.argv[2], **arrays(*loaded), **operators(reduced), **outputs(reduced))
print("@@messages@@ " + json.dumps(records))
"""


@pytest.mark.slow
def test_the_files_are_read_back_by_another_process(tmp_path):
    """Written here, read by another process that builds the structure again from the same setup: it says so (an INFO
    "read from" per step; that of `concatenate_basis`, in the same logger, left aside), computes neither, and its modes,
    static basis, reduced model, static and transient (10 steps) equal those of this process bit for bit (a fresh
    process takes some 25 s, its imports and compilations)."""
    _, structure = blocks()
    mine = steps(structure, tmp_path)
    reduced = reduced_of(structure, *mine)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "tests"), str(ROOT / "meshes"), str(ROOT)]),
               JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    done = subprocess.run([sys.executable, "-c", SCRIPT, str(tmp_path), str(tmp_path / "other.npz")], cwd=ROOT,
                          env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    said = json.loads(next(line for line in done.stdout.splitlines() if line.startswith("@@messages@@"))[13:])
    steps_said = [m.split(" (")[0] for m in said if m.startswith(("modal analysis", "static basis"))]
    assert steps_said == [f"modal analysis: read from {tmp_path / 'modes.npz'}",
                          f"static basis: read from {tmp_path / 'static.npz'}"], said
    other = np.load(tmp_path / "other.npz")
    expected = {**arrays(*mine), **operators(reduced), **outputs(reduced)}
    assert sorted(other.files) == sorted(expected)
    for name, array in expected.items():
        np.testing.assert_array_equal(other[name], array, err_msg=name)


def test_a_live_value_changed_reads_the_files_and_the_reduced_model_takes_it(tmp_path, caplog):
    """The files written with the declared friction 0.3, descent 1e-3, drive (1, 2, 0), gap ramp 2e-4 and initial
    velocity 0; a structure built again from a setup of friction 0.5, descent 2e-3, drive (2, 1, 0), gap ramp 1e-4 and
    initial velocity 0.05 reads both (K, M, G and the loads per unit value do not hold these values), and the reduced
    model of that structure takes the new values: its static, transient (10 steps) and the derivative of the normal
    force in the friction equal those of the chain without files on the new structure, bit for bit, and differ from
    those of the first structure."""
    _, first = blocks()
    old = outputs(reduced_of(first, *steps(first, tmp_path)), transient=False)
    _, second = blocks(friction=0.5, press=-2e-3, drive=(2.0, 1.0, 0.0), ramp=1e-4, seed=0.05)
    with caplog.at_level(logging.INFO):
        loaded = reduced_of(second, *steps(second, tmp_path))
    assert read(caplog, MODAL) and read(caplog, STATIC)
    fresh = reduced_of(second, *steps(second, None))
    equal(operators(loaded), operators(fresh))
    expected = outputs(fresh)
    equal(outputs(loaded), expected)
    assert np.abs(old["static force"] - expected["static force"]).max() > 1e-3 * np.abs(old["static force"]).max()

    def normal(reduced, mu):
        return jnp.sum(dj.analysis.static_analysis(reduced, {"touch.friction": mu}).contact.normal)

    slope = jax.grad(normal, argnums=1)
    assert float(slope(loaded, 0.4)) == float(slope(fresh, 0.4)) != 0.0


#: What the steps depend on, and how the INFO names it: (the setup, the keywords of `steps`, the step, the words).
CHANGES = {
    "modulus": (dict(E=700.0), {}, MODAL, "the stiffness K"),
    "modulus, static": (dict(E=700.0), {}, STATIC, "the stiffness K, the loads F"),
    "density": (dict(rho=3.0), {}, MODAL, "the mass M"),
    "n_modes": ({}, dict(modes=5), MODAL, "n_modes"),
    "a load more": (dict(push=True), {}, STATIC, "the loads F"),
    "what": ({}, dict(what=("touch",)), STATIC, "the loads F; what"),
    "backend": ({}, dict(backend="pardiso"), STATIC, "backend"),
    "region": (dict(press_nodes="part"), {}, STATIC, "the stiffness K, the rows of the pairs G, the loads F"),
    "mesh": (dict(scale=1.01), {}, STATIC, "the stiffness K, the rows of the pairs G, the loads F"),
}


@pytest.fixture(scope="module")
def written(tmp_path_factory) -> dict:
    """The bytes of the two files of the declared model, 6 modes, the contact and the loads."""
    folder = tmp_path_factory.mktemp("written")
    steps(blocks()[1], folder)
    return {name: (folder / name).read_bytes() for name in ("modes.npz", "static.npz")}


def files(folder: Path, written: dict) -> Path:
    for name, data in written.items():
        (folder / name).write_bytes(data)
    return folder


@pytest.mark.parametrize("change", list(CHANGES))
def test_an_input_changed_computes_again_and_says_what(change, written, tmp_path, caplog):
    """A modulus (K, and F: the loads of the imposed displacements, -K_fp L), a density (M), ``n_modes``, a load more
    (F), ``what``, ``backend`` (PARDISO, when MKL is installed: SuperLU wrote the file), the region of an imposed
    displacement (the free dofs: K, G and F), the coordinates of the nodes: the file of the step is not read; an INFO
    says which part of its key differs, the step computes (the result of the computation without the file, bit for bit)
    and writes the file over, and the next call reads it."""
    declared, keywords, logger, words = CHANGES[change]
    if keywords.get("backend") == "pardiso" and "pardiso" not in dj.linalg.backend_names():
        pytest.skip("PARDISO absent (Intel MKL not installed): the default of these 192 dofs is SuperLU")
    _, structure = blocks(**declared)
    folder = files(tmp_path, written)
    with caplog.at_level(logging.INFO):
        built = steps(structure, folder, **keywords)
    said, what = messages(caplog, logger), "modal analysis" if logger == MODAL else "static basis"
    name, step = ("modes.npz", "modes") if logger == MODAL else ("static.npz", "columns")
    assert not read(caplog, logger)
    assert f"{what}: {folder / name} holds the result of other inputs: {words} differ: the {step} are computed, then " \
           "written there" in said, said
    equal(arrays(*built), arrays(*steps(structure, None, **keywords)))
    with caplog.at_level(logging.INFO):
        caplog.clear()
        steps(structure, folder, **keywords)
    assert read(caplog, logger)


def test_the_key_holds_the_solver_chosen(written, tmp_path, caplog, monkeypatch):
    """The key holds the solver that factorizes, not the keyword: ``backend="superlu"`` reads the files that
    ``backend=None`` wrote (SuperLU, the default of the host for these 192 dofs); ``DYNA_JAX_SOLVER=pardiso`` (when
    MKL is installed) computes both steps again, the INFO saying that the solver differs."""
    _, structure = blocks()
    folder = files(tmp_path, written)
    with caplog.at_level(logging.INFO):
        steps(structure, folder, backend="superlu")
    assert read(caplog, STATIC) and read(caplog, MODAL), caplog.text
    if "pardiso" not in dj.linalg.backend_names():
        return
    monkeypatch.setenv("DYNA_JAX_SOLVER", "pardiso")
    caplog.clear()
    with caplog.at_level(logging.INFO):
        steps(structure, folder)
    assert any("the solver differ" in m for m in messages(caplog, MODAL)), messages(caplog, MODAL)
    assert any("backend differ" in m for m in messages(caplog, STATIC)), messages(caplog, STATIC)


def with_manifest(data: bytes, **fields) -> bytes:
    """The file ``data`` with these ``fields`` of its manifest replaced (another ``format``, a broken ``key``)."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as zipped, zipfile.ZipFile(out, "w") as copy:
        for item in zipped.infolist():
            content = zipped.read(item)
            if item.filename == "manifest.npy":
                manifest = json.loads(str(np.lib.format.read_array(io.BytesIO(content))[()]))
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, np.array(json.dumps({**manifest, **fields})))
                content = buffer.getvalue()
            copy.writestr(item, content)
    return out.getvalue()


def test_a_file_that_cannot_be_read_is_computed_again(written, tmp_path, caplog, monkeypatch):
    """A truncated file, a file that is not a zip, an npz of other arrays, the file of the other step, a manifest
    broken (its key not a mapping), of another version of dyna_jax, or of another code of dyna_jax (a module that
    computes the step changed, here ``linalg/eigen.py`` and ``reduction/basis.py``): the step computes and writes the
    file over, never an exception, and the INFO says why."""
    _, structure = blocks()
    foreign = io.BytesIO()
    np.savez(foreign, x=np.zeros(3))
    cases = {"truncated": (written["static.npz"][: len(written["static.npz"]) // 2], "cannot be read (BadZipFile"),
             "not a zip": (b"not a zip file at all", "cannot be read (ValueError"),
             "other arrays": (foreign.getvalue(), "cannot be read (KeyError"),
             "the other step": (written["modes.npz"], "is of the format 'dyna_jax.modal/1', this step reads "
                                "'dyna_jax.static_basis/1'"),
             "broken manifest": (with_manifest(written["static.npz"], key=[]), "cannot be read (AttributeError")}
    path = tmp_path / "static.npz"
    for case, (data, words) in cases.items():
        path.write_bytes(data)
        with caplog.at_level(logging.INFO):
            caplog.clear()
            dj.reduction.static_basis(structure, ["touch", "loads"], cache=path)
        said = messages(caplog, STATIC)
        assert not read(caplog, STATIC), case
        assert any(m.startswith(f"static basis: {path} {words}") for m in said), (case, said)
        assert any(m.startswith(f"static basis: written to {path}") for m in said), case
    files(tmp_path, written)
    monkeypatch.setattr(_cache, "__version__", "0.0.9")
    with caplog.at_level(logging.INFO):
        caplog.clear()
        steps(structure, tmp_path)
    for logger, name in ((MODAL, "modes.npz"), (STATIC, "static.npz")):
        assert any(f"{tmp_path / name} was written by dyna_jax {dj.__version__}, this one is 0.0.9" in m
                   for m in messages(caplog, logger)), messages(caplog, logger)
    monkeypatch.undo()
    code = _cache.code

    def changed(entries):
        out = dict(code(entries))
        out.update({name: "0" * 16 for name in ("linalg/eigen.py", "reduction/basis.py") if name in out})
        return out

    monkeypatch.setattr(_cache, "code", changed)
    files(tmp_path, written)
    with caplog.at_level(logging.INFO):
        caplog.clear()
        steps(structure, tmp_path)
    assert any("holds the result of other inputs: the code of dyna_jax (linalg/eigen.py) differ" in m
               for m in messages(caplog, MODAL)), messages(caplog, MODAL)
    words = "holds the result of other inputs: the code of dyna_jax (linalg/eigen.py, reduction/basis.py) differ"
    assert any(words in m for m in messages(caplog, STATIC)), messages(caplog, STATIC)


class _OnTheCard:
    """A backend of the GPU, by its attributes alone (``where``, ``platforms``): refused before any use."""
    name, where, platforms = "card", "device", ("gpu",)


def test_the_backend_the_path_and_the_refusals(tmp_path, caplog, monkeypatch):
    """``backend="superlu"`` gives the static basis of the default backend (SuperLU for these 192 dofs, below
    `linalg.backends.SMALL`; the INFO names it, ``default`` or not) bit for bit; ``"pardiso"`` (when MKL is installed)
    the same to 1e-10 (the round-off of another factorization; measured 1.0e-15); an unknown name and a backend of the
    GPU refused, given or named by ``DYNA_JAX_SOLVER``. ``cache=`` a folder or not a path refused; its folder made; a
    file that cannot be written leaves a WARNING and the result is returned; ``cache=`` under a trace of JAX
    refused, and the static basis under a trace too."""
    _, structure = blocks()
    K, M = structure.stiffness(), structure.mass()
    with caplog.at_level(logging.INFO):
        default = dj.reduction.static_basis(structure, ["touch", "loads"])
    assert any("factorization (superlu, default)" in m for m in messages(caplog, STATIC)), messages(caplog, STATIC)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        chosen = dj.reduction.static_basis(structure, ["touch", "loads"], backend="superlu")
    assert any("factorization (superlu) " in m for m in messages(caplog, STATIC))
    np.testing.assert_array_equal(np.asarray(chosen), np.asarray(default))
    if "pardiso" in dj.linalg.backend_names():
        other = np.asarray(dj.reduction.static_basis(structure, ["touch", "loads"], backend="pardiso"))
        assert np.abs(other - np.asarray(default)).max() <= 1e-10 * np.abs(np.asarray(default)).max()
    with raises(ValueError, "unknown sparse solver 'nope'"):
        dj.reduction.static_basis(structure, "touch", backend="nope")
    monkeypatch.setitem(backends._BACKENDS, "card", _OnTheCard())
    with raises(ValueError, "static_basis: backend='card' is a backend of the GPU, but the static modes are computed "
                            "on the host"):
        dj.reduction.static_basis(structure, "touch", backend="card")
    monkeypatch.setenv("DYNA_JAX_SOLVER", "card")
    with raises(ValueError, "DYNA_JAX_SOLVER='card' names a backend of the GPU, but the variable chooses the sparse "
                "solver of the host"):
        dj.reduction.static_basis(structure, "touch")
    monkeypatch.delenv("DYNA_JAX_SOLVER")
    for call in (lambda cache: dj.analysis.modal_analysis(K, M, 4, cache=cache),
                 lambda cache: dj.reduction.static_basis(structure, "touch", cache=cache)):
        with raises(ValueError, "is a folder; give the path of a file"):
            call(tmp_path)
        with raises(TypeError, "cache is the path of a file (str or pathlib.Path) or None, got int"):
            call(3)
    deep = tmp_path / "a" / "b" / "modes.npz"
    dj.analysis.modal_analysis(K, M, 4, cache=str(deep))
    assert deep.is_file() and [p.name for p in deep.parent.iterdir()] == ["modes.npz"]
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with caplog.at_level(logging.INFO):
            caplog.clear()
            modal = dj.analysis.modal_analysis(K, M, 4, cache=locked / "modes.npz")
            static = dj.reduction.static_basis(structure, ["touch", "loads"], cache=locked / "static.npz")
    finally:
        locked.chmod(0o700)
    warned = [r.name for r in caplog.records if r.levelno == logging.WARNING and "could not be written to" in
              r.getMessage()]
    assert warned == [MODAL, STATIC], warned
    np.testing.assert_array_equal(np.asarray(static), np.asarray(default))
    np.testing.assert_array_equal(np.asarray(modal.modes), np.asarray(dj.analysis.modal_analysis(K, M, 4).modes))
    assert list(locked.iterdir()) == []
    with raises(ValueError, "modal_analysis: cache= reads and writes a file from the bytes of its inputs, on the host"):
        jax.jit(lambda K: dj.analysis.modal_analysis(K, M, 4, cache=tmp_path / "traced.npz").eigenvalues)(K)
    with raises(ValueError, "static_basis: the static basis is built on the host from concrete values"):
        jax.jit(lambda E: dj.reduction.static_basis(structure, "touch", {"upper.E": E}).vectors)(600.0)


# ----------------------------------------------------------------------------------------------- the pin-disc
@pytest.mark.slow
def test_the_basis_of_notebook_13_written_and_read_again(tmp_path):
    """The basis of notebook 13 (the pin-disc of the author's thesis, ``HYTWIN_PINDISC``: its deck, case 736; the same
    declarations, 50 modes and the static modes of the contact and of the loads, orthonormal in K, the default
    backend: PARDISO when MKL is installed): the two files written (their sizes and the times in the decision), then
    read by a structure built again from the setup (another session): the same basis and reduced operators bit for
    bit, and the pressing at 202.07 N (a Newton on the descent "ends.z", as cell 22 of the notebook) the same descent
    and normal force bit for bit; a structure of another friction (a live value) reads them too."""
    import time
    root = os.environ.get("HYTWIN_PINDISC")
    if not root or not (Path(root) / "ansys" / "model.cdb").is_file():
        pytest.skip("real data absent: set HYTWIN_PINDISC to the folder holding ansys/model.cdb")
    setup = pin_disc(Path(root))

    def chain(structure):
        modal, static = steps(structure, tmp_path, modes=50, what=("rub", "loads"))
        basis = dj.reduction.concatenate_basis([modal.modes, static], orthonormal=structure.stiffness())
        return dj.reduction.reduce(basis, structure), basis

    began = time.perf_counter()
    built, basis = chain(setup.build())
    building = time.perf_counter() - began
    sizes = [(tmp_path / name).stat().st_size for name in ("modes.npz", "static.npz")]
    assert built.n_dofs == basis.shape[1] == 1379, built
    structure = setup.build()
    began = time.perf_counter()
    loaded, again = chain(structure)
    reading = time.perf_counter() - began
    np.testing.assert_array_equal(again, basis)
    del basis, again
    equal(operators(loaded), operators(built))
    first, second = pressing(built), pressing(loaded)
    assert first == second, (first, second)
    setup.contact("rub", slave="CONTACTNODE", master="TARGETNODE", penalty=10.0, friction=0.4,
                  gap=structure.values["rub.gap"], drive=structure.values["rub.drive"])
    other, _ = chain(setup.build())
    assert float(other.structure.values["rub.friction"]) == 0.4
    print(f"\npin-disc basis: built and written in {building:.1f} s, {sizes[0] / 1e6:.1f} MB and "
          f"{sizes[1] / 1e6:.1f} MB, read and reduced in {reading:.1f} s; pressed at ends.z = {first[0] * 1e6:.4f} "
          f"um, N = {first[1]:.6f} N")


def pin_disc(root: Path):
    """The setup of notebook 13, case 736 (its cells 7 to 14)."""
    from scipy.interpolate import RBFInterpolator
    deck = dj.exchange.read_deck(root / "ansys" / "model.cdb", units="m")
    mesh = dj.model.Mesh.from_deck(deck)
    tree = dj.model.ProductTree.from_deck(deck)
    setup = dj.model.Setup(mesh, tree)
    setup.material("disc", E=130e9, nu=0.21, rho=7110.0, damping_mass=13.0, damping_stiffness=1e-6)
    setup.assign("disc", cells="model/DISC")
    setup.material("blade", E=77e9, nu=0.32, rho=2760.0, damping_mass=38.0, damping_stiffness=1e-6)
    setup.assign("blade", cells="model/LAME")
    setup.material("mass", E=210e9, nu=0.30, rho=7850.0, damping_mass=13.0, damping_stiffness=1e-6)
    setup.assign("mass", cells="model/MASS")
    E = {"x": 2.0e9, "y": 1.7e9, "z": 2.0e9}
    setup.material("pad", law="orthotropic_elastic", rho=2400.0, Ex=E["x"], Ey=E["y"],
                   Ez=E["z"], nu_xy=0.15 * E["x"] / E["y"], nu_yz=0.15 * E["y"] / E["z"],
                   nu_xz=0.15 * E["x"] / E["z"], G_xy=2.0e9 / 2.3, G_yz=1.7e9 / 2.3, G_xz=2.0e9 / 2.3,
                   damping_mass=350.0, damping_stiffness=1e-6)
    setup.assign("pad", cells="model/PATIN")
    setup.elements("all", integration="bbar")
    setup.displacement("clamp", "CL_DISC", x=0.0, y=0.0, z=0.0)
    setup.displacement("ends", ["BC_ENTRE", "BC_SORTI"], x=0.0, y=0.0, z=-1.4e-4)
    x = mesh.nodes
    pad = mesh.node_sets["CONTACTNODE"]
    px, py = x[pad, 0], x[pad, 1]
    theta, phi, form = -38.292836e-6, -6.6683656e-6, -64.010271e-6
    plane = -50.0 * theta * px - 50.0 * phi * py
    yn = py - py.min()
    shape = (-10.37291 * px**3 + 4.20395 * yn**3 - 0.88392 * px**2 * yn + 0.63538 * yn**3 + 0.47046 * px**2
             - 0.00447 * yn**2 - 0.02221 * px * yn - 0.00566 * px - 0.00128 * yn + 0.00002)
    inside = (np.abs(px) <= 0.01025 - 1.5e-3) & (py >= 0.09 + 1.5e-3) & (py <= 0.11 - 1.5e-3)
    points = np.column_stack([px, py])
    shape[~inside] = RBFInterpolator(points[inside], shape[inside])(points[~inside])
    shape = (shape.max() - shape) / (shape.max() - shape.min())
    topo = plane + form * shape
    topo = topo - topo.min()
    gap = np.zeros(mesh.n_nodes)
    gap[pad] = topo.max() - topo
    omega = 2.0 * np.pi * 200.0 / 60.0
    drive = omega * np.stack([x[:, 1], -x[:, 0], np.zeros(mesh.n_nodes)], axis=1)
    setup.contact("rub", slave="CONTACTNODE", master="TARGETNODE", penalty=10.0, friction=0.46576008, gap=gap,
                  drive=drive)
    setup.initial_velocity("seed", "CONTACTNODE", x=0.0, y=0.0, z=0.0)
    return setup


def pressing(reduced, force: float = 202.07) -> tuple:
    """``(ends.z, N)``: the descent that presses the pad on the disc with ``force`` (N), by a Newton on the total
    normal force and its derivative (``jax.jvp``), from the declared guess (cell 22 of notebook 13)."""
    pad = reduced.rows("CONTACTNODE")

    @jax.jit
    def force_and_slope(reduced, z):
        def normal(z):
            return jnp.sum(dj.analysis.static_analysis(reduced, {"ends.z": z}).contact.force[pad, 2])
        return jax.jvp(normal, (z,), (jnp.ones_like(z),))

    z = jnp.asarray(float(reduced.structure.values["ends.z"]))
    for _ in range(10):
        value, slope = force_and_slope(reduced, z)
        if abs(float(value) - force) < 1e-6 * force:
            break
        z = z + (force - value) / slope
    return float(z), float(value)
