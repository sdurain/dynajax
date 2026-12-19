"""The public names of dyna_jax: one public entry per operation (the rule written in ``docs/api-audit/README.md``).

What a test can check of the rule: every public name of a package is in its ``__all__`` or is one of its modules (no
other way to reach a name: a reader by format, a helper imported by the package), every name of ``__all__`` exists,
and the names that the cleanup of the duplicates removed (step N of the plan of the setup) are gone, without alias.
That two public names do not do the same thing is the review's (``audit_api.py`` lists the identical bodies and the
delegations to read).
"""
import __future__
import importlib
import importlib.util
import pkgutil
import types

import pytest

import dyna_jax as dj

PACKAGES = ["dyna_jax"] + [f"dyna_jax.{name}" for name in dj.__all__ if isinstance(getattr(dj, name), types.ModuleType)]


@pytest.mark.parametrize("name", PACKAGES)
def test_every_public_name_of_a_package_is_in_its_all_or_is_one_of_its_modules(name):
    package = importlib.import_module(name)
    modules = {module.name for module in pkgutil.iter_modules(package.__path__)}
    extra = sorted(attribute for attribute, value in vars(package).items()
                   if not attribute.startswith("_") and attribute not in package.__all__ and attribute not in modules
                   and not isinstance(value, __future__._Feature))
    assert extra == [], f"{name}: public names outside __all__ {extra}"
    assert [n for n in package.__all__ if not hasattr(package, n)] == []
    assert all(not isinstance(getattr(package, n), types.ModuleType) or n in modules for n in package.__all__)


#: The names removed by the cleanup of the duplicates, and the one entry of each operation.
REMOVED = {
    "dyna_jax.elements": {"FACETS": "model.Mesh.boundary()"},
    "dyna_jax.elements.segment": {"FACETS": "model.Mesh.boundary()", "reference": "elements.reference_element"},
    "dyna_jax.elements.hex8": {"reference": "elements.reference_element"},
    "dyna_jax.elements.hex20": {"reference": "elements.reference_element"},
    "dyna_jax.elements.tet4": {"reference": "elements.reference_element"},
    "dyna_jax.elements.tet10": {"reference": "elements.reference_element"},
    "dyna_jax.elements.quad4": {"reference": "elements.reference_element"},
    "dyna_jax.elements.quad8": {"reference": "elements.reference_element"},
    "dyna_jax.elements.tri3": {"reference": "elements.reference_element"},
    "dyna_jax.elements.tri6": {"reference": "elements.reference_element"},
    "dyna_jax.elements.solid": {"stiffness_matrices": "Structure.stiffness", "mass_matrices": "Structure.mass",
                                "block_geometry": "solid.geometry, by jax.vmap"},
    "dyna_jax.linalg": {"CSCStructure": "SparseMatrix.to_scipy"},
    "dyna_jax.linalg.sparse": {"CSCStructure": "SparseMatrix.to_scipy"},
    "dyna_jax.analysis": {"spectrum_scale": "ModalResult.spectrum_scale", "reduced_model": "reduction.reduce",
                          "ReducedModel": "reduction.ReducedModel"},
    "dyna_jax.analysis.modal": {"spectrum_scale": "ModalResult.spectrum_scale"},
    "dyna_jax.exchange": {"read_abaqus_inp": "read_deck", "read_ansys_cdb": "read_deck", "read_meshio": "read_deck",
                          "read_nastran": "read_deck", "read_unv": "read_deck", "MESH_FORMATS": "EXTENSIONS"},
}


@pytest.mark.parametrize("module, removed", REMOVED.items())
def test_the_removed_names_are_gone_without_alias(module, removed):
    module = importlib.import_module(module)
    assert [name for name in removed if hasattr(module, name)] == []


def test_the_reduced_model_of_analysis_is_gone():
    """Task RB1: ``analysis.reduced_model`` and its module ``analysis.reduced`` (and its files,
    ``analysis._reduced_cache``) gave way to ``reduction.static_basis``, ``concatenate_basis`` and ``reduce``, without
    alias."""
    assert [name for name in ("dyna_jax.analysis.reduced", "dyna_jax.analysis._reduced_cache")
            if importlib.util.find_spec(name) is not None] == []


def test_the_removed_attributes_of_the_classes_are_gone():
    """``Structure.n_free`` and ``dim`` (``structure.dofmap.n_free``, ``structure.dofmap.dofs_per_node``), the element
    matrices of a structure (``stiffness`` and ``mass`` assemble them), ``DofMap.global_dofs`` (``free_dofs``)."""
    for cls, names in [(dj.model.Structure, ("n_free", "dim", "element_stiffness", "element_mass")),
                       (dj.assembly.DofMap, ("global_dofs",))]:
        assert [name for name in names if hasattr(cls, name)] == []


#: The public entries of the time integration (plan ``docs/plans/2026-11-26-time-integration.md``, its Vérification 1),
#: in the one package that holds them: the analysis, its settings, its result and state, the choices of its settings.
TIME_INTEGRATION = ("transient_analysis", "transient_settings", "TransientSettings", "TransientResult",
                    "TransientState", "SCHEMES", "DERIVATIVES", "MASSES")


def test_the_time_integration_has_one_public_entry_per_operation():
    """The transient analysis of a structure is ``analysis.transient_analysis`` and nothing else: its names in
    ``analysis.__all__`` only (no other package exports them, nor a name of its own with "transient"); ``integrators``
    exports the protocol of the second-order systems and the structural schemes, for a system of the user's own
    (task T09.4, decision ``2026-12-16-public-protocol.md``: renamed without alias, the first order private), and
    no integrator of matrices (task TR1, decision ``2026-12-04-one-transient.md``: ``Diffrax`` and ``DiffraxState``
    removed, without alias); the two declarations are methods of `Setup` and the lumped mass a keyword of
    ``Structure.mass``; the scene and the film of a transient result are those of every result (``view.scene``,
    ``view.film``). The damping matrix is ``Structure.damping`` (task T02.3, the C of the complex modes), with the
    same ``lumped`` keyword as ``mass``."""
    assert set(TIME_INTEGRATION) <= set(dj.analysis.__all__)
    for name in PACKAGES:
        package = importlib.import_module(name)
        if name != "dyna_jax.analysis":
            assert not set(TIME_INTEGRATION) & set(package.__all__), name
            assert not [n for n in package.__all__ if "transient" in n.lower()], name
    assert dj.integrators.__all__ == ["CentralDifference", "GeneralizedAlpha", "PathSteps", "SecondOrderState",
                                      "SecondOrderSystem", "StepSolution", "TERM"]
    assert not hasattr(dj.integrators, "Diffrax") and not hasattr(dj.integrators, "DiffraxState")
    private = {"_system": ("_SecondOrderSystem", "_State", "_Solved", "_TERM"),
               "_schemes": ("_GeneralizedAlpha", "_CentralDifference", "_PathSteps")}
    for module, names in private.items():          # T09.4: the private names are gone, without alias
        assert [n for n in names if hasattr(getattr(dj.integrators, module), n)] == [], module
    first_order = ("FirstOrderSystem", "FirstOrderState", "Theta", "AdaptiveSteps")
    assert not [n for n in first_order if hasattr(dj.integrators, n)]   # private until a first-order physics
    assert dj.view.__all__ == ["Style", "figure", "film", "mac_figure", "scene", "shot", "show"]   # no plotter (E14);
    # mac_figure: the MAC of analysis.mac in the format of the app (T02.13)
    for method in ("initial_velocity", "damping"):
        assert callable(getattr(dj.model.Setup, method))
    public = [n for n in vars(dj.model.Structure) if not n.startswith("_")]
    assert [n for n in public if "lumped" in n or "damping" in n or "inertia" in n] == ["damping"]
    assert "lumped" in dj.model.Structure.mass.__code__.co_varnames
    assert "lumped" in dj.model.Structure.damping.__code__.co_varnames


#: The public names of the statuses of a contact pair (task E3, decision ``docs/decisions/2026-12-02-contact-pair-
#: outputs.md``), in ``model.__all__``, the values of ``ContactState.status``.
STATUSES = ("STATUSES", "OPEN", "STUCK", "SLIDING")


def test_the_outputs_of_the_contact_pairs_have_one_public_entry():
    """The statuses of a pair by name (`model.STATUSES`, `OPEN`, `STUCK`, `SLIDING`) in ``model.__all__`` only, the
    objects of ``model.contact``; the forces of the pairs are fields of `ContactState` (``normal``, ``tangential``),
    the pairs of a contact the method ``Structure.contact_pairs``: no function of their own, no other public name of
    `Structure` with "pairs"."""
    assert set(STATUSES) <= set(dj.model.__all__)
    for name in PACKAGES:
        if name != "dyna_jax.model":
            assert not set(STATUSES) & set(importlib.import_module(name).__all__), name
    assert all(getattr(dj.model, n) is getattr(dj.model.contact, n) for n in STATUSES)
    assert {"normal", "tangential", "status"} <= set(dj.model.ContactState._fields)
    public = [n for n in vars(dj.model.Structure) if not n.startswith("_")]
    assert [n for n in public if "pairs" in n] == ["contact_pairs"]


#: The public names of the harmonic analysis (task T02.1, decision ``docs/decisions/2026-12-02-harmonic-analysis.md``),
#: in ``analysis.__all__``: the analysis, its settings, its result, the choices of its settings.
HARMONIC = ("harmonic_analysis", "harmonic_settings", "HarmonicSettings", "HarmonicResult", "HARMONIC_METHODS",
            "HARMONIC_SOLVERS")


def test_the_harmonic_analysis_has_one_public_entry():
    """The harmonic response of a structure is ``analysis.harmonic_analysis`` and nothing else: its names in
    ``analysis.__all__`` only, no other package with a name of its own with "harmonic"; the phase of a load is a
    keyword of the four load declarations of `Setup` (a named value ``"<name>.phase"``), not a method; the complex
    factorization is ``linalg.factorize`` (no other entry with "complex")."""
    assert set(HARMONIC) <= set(dj.analysis.__all__)
    for name in PACKAGES:
        if name != "dyna_jax.analysis":
            names = importlib.import_module(name).__all__
            assert not set(HARMONIC) & set(names), name
            assert not [n for n in names if "harmonic" in n.lower() or "complex" in n.lower()], name
    for method in ("force", "pressure", "gravity", "displacement"):
        assert "phase" in getattr(dj.model.Setup, method).__code__.co_varnames
    for cls in (dj.model.Setup, dj.model.Structure):
        assert [n for n in vars(cls) if not n.startswith("_") and "phase" in n] == []


#: The public names of the complex modes (task T02.3, decision ``docs/decisions/2026-12-03-complex-modes.md``): the
#: choices of their methods in ``analysis.__all__``, the damping matrix a method of `Structure`; the analysis is
#: ``modal_analysis`` (its keyword ``C``, its setting ``symmetric``), the left modes a field of ``ModalResult``.
def test_the_complex_modes_are_a_variant_of_the_modal_analysis():
    """One entry: ``analysis.modal_analysis`` with ``C=`` or ``modal_settings(symmetric=False)``; ``COMPLEX_METHODS``
    in ``analysis.__all__`` only, no other public name with "complex" or "quadratic" in any package; ``left_modes``
    the last field of ``ModalResult``; ``Structure.damping`` public, ``Structure._damping`` its kernel."""
    import inspect

    assert "COMPLEX_METHODS" in dj.analysis.__all__ and dj.analysis.COMPLEX_METHODS == ("arnoldi", "dense", "homotopy")
    for name in PACKAGES:
        names = importlib.import_module(name).__all__
        assert [n for n in names if "complex" in n.lower() or "quadratic" in n.lower()] == \
            (["COMPLEX_METHODS"] if name == "dyna_jax.analysis" else []), name
    assert dj.analysis.ModalResult._fields[-1] == "left_modes"
    assert "C" in inspect.signature(dj.analysis.modal_analysis).parameters
    assert "symmetric" in inspect.signature(dj.analysis.modal_settings).parameters
    assert callable(dj.model.Structure.damping) and callable(dj.model.Structure._damping)


#: The public names of the linearization about a static equilibrium (task T02.4, option A of T02.9, decision
#: ``docs/decisions/2026-12-03-linearized-system.md``): ``linearize`` and ``LinearizedSystem`` in ``analysis.__all__``;
#: its modes are those of ``modal_analysis`` on its matrices (no modal analysis of a structure, no other entry).
def test_the_linearization_has_one_public_entry():
    """One entry, ``analysis.linearize`` -> ``analysis.LinearizedSystem`` (stiffness, mass, damping, values,
    symmetric; ``free_dofs``), no other public name with "lineari", "prestress" or "tangent" in any package; the
    modes of the system are ``modal_analysis(system.stiffness, system.mass, ...)``. The damping of the slip is a
    keyword of it (``slip_damping``, task T02.10), no name of its own; so is the projection on a basis (``basis``,
    task T02.12)."""
    import inspect

    for name in PACKAGES:
        names = importlib.import_module(name).__all__
        found = [n for n in names if any(word in n.lower() for word in ("lineari", "prestress", "tangent"))]
        assert found == (["LinearizedSystem", "linearize"] if name == "dyna_jax.analysis" else []), name
    assert list(inspect.signature(dj.analysis.linearize).parameters) == ["structure", "start", "values", "lumped",
                                                                         "slip_damping", "friction", "basis"]
    public = [n for n in dj.analysis.LinearizedSystem.__dataclass_fields__ if not n.startswith("_")]
    assert public == ["stiffness", "mass", "damping", "values", "symmetric"]
    assert callable(dj.analysis.LinearizedSystem.free_dofs)


#: The public name of the basis of the homotopy (task T02.12, decision ``docs/decisions/2026-12-17-reduced-cea.md``):
#: ``reduction.homotopy_basis``; the reduced analysis is ``linearize(..., basis=)`` then ``modal_analysis``.
def test_the_basis_of_the_homotopy_has_one_public_entry():
    """One entry, ``reduction.homotopy_basis``, in ``reduction.__all__`` only; no other public name with "homotopy"
    in any package (the method is the string ``"homotopy"`` of ``modal_settings``)."""
    for name in PACKAGES:
        names = importlib.import_module(name).__all__
        assert [n for n in names if "homotopy" in n.lower()] == \
            (["homotopy_basis"] if name == "dyna_jax.reduction" else []), name


#: The public name of the matrices given without a mesh (task TR3, decision ``docs/decisions/2026-12-04-matrix-model
#: .md``): ``model.MatrixModel``, taken by the analyses of a structure; no analysis nor settings of its own.
def test_the_matrix_model_has_one_public_entry():
    """One entry, ``model.MatrixModel(K, M, C=None, *, loads=None)``, in ``model.__all__`` only; no other public name
    with "matri" in any package but ``linalg``'s (``SparseMatrix``, ``SingularMatrixError``); its public names those
    of a structure (``values``, ``stiffness``, ``mass``, ``damping``, ``load``) and its sizes (``n_dofs``, ``sparse``,
    ``names``): its analyses are ``transient_analysis`` and ``static_analysis``."""
    import inspect

    for name in PACKAGES:
        names = importlib.import_module(name).__all__
        found = [n for n in names if "matri" in n.lower()]
        expected = {"dyna_jax.model": ["MatrixModel"], "dyna_jax.linalg": ["SingularMatrixError", "SparseMatrix"]}
        assert found == expected.get(name, []), name
    assert list(inspect.signature(dj.model.MatrixModel).parameters) == ["K", "M", "C", "loads"]
    public = [n for n in vars(dj.model.MatrixModel) if not n.startswith("_") and not n.startswith("tree_")]
    assert public == ["n_dofs", "sparse", "names", "values", "stiffness", "mass", "damping", "load"]


#: The public names of a spin (task T06.1, decision ``docs/decisions/2026-12-15-spin.md``): the declaration
#: ``Setup.spin`` and the gyroscopic matrix ``Structure.gyroscopic``; the softening is in ``stiffness``, the centrifugal
#: load in ``load``, the analyses are those of today (no analysis, settings or matrix of its own).
def test_the_spin_has_one_declaration_and_one_matrix():
    """One declaration, ``Setup.spin(name, cells=None, *, speed, axis=None, point=None)``, and one matrix,
    ``Structure.gyroscopic(values=None)``; no other public name with "spin", "gyro", "coriolis" or "centrifug" in any
    package nor in `Setup` and `Structure`."""
    import inspect

    for name in PACKAGES:
        names = importlib.import_module(name).__all__
        assert not [n for n in names if any(w in n.lower() for w in ("spin", "gyro", "coriolis", "centrifug"))], name
    for cls, expected in ((dj.model.Setup, ["spin"]), (dj.model.Structure, ["gyroscopic"])):
        found = [n for n in vars(cls) if not n.startswith("_")
                 and any(w in n.lower() for w in ("spin", "gyro", "coriolis", "centrifug"))]
        assert found == expected, cls
    assert list(inspect.signature(dj.model.Setup.spin).parameters) == ["self", "name", "cells", "speed", "axis",
                                                                       "point"]
    assert list(inspect.signature(dj.model.Structure.gyroscopic).parameters) == ["self", "values"]
