"""The reference page and the theory of each public name: the links at the end of its API page.

One entry per public function and class (the ``__all__`` of the packages of ``dyna_jax``) and per declaration of
``model.Setup``; a module of ``elements`` stands for what it defines. ``TOPICS[name]`` is ``(page, theory)``: the page
of the site that says how to use it, and the label of the section of the theory it applies, or None for a utility that
applies none (it reads, writes, stores or draws). ``tests/test_docs_site.py`` checks that every public name has an
entry, that no entry is left over, and that the pages and the labels exist.
"""
from __future__ import annotations


def _same(names: str, page: str, theory: str | None) -> dict[str, tuple[str, str | None]]:
    """The entries of several names (separated by spaces) of one subject."""
    return {name: (page, theory) for name in names.split()}


TOPICS: dict[str, tuple[str, str | None]] = {
    # -- analysis
    **_same("analysis.static_analysis analysis.StaticResult", "analyses/static", "th-ns-equilibrium"),
    **_same("analysis.modal_analysis analysis.ModalResult", "analyses/modal", "th-ep-real"),
    "analysis.modal_settings": ("analyses/modal", "th-ep-methods"),
    "analysis.linearize": ("analyses/complex_modes", "th-ep-linearize"),
    "analysis.LinearizedSystem": ("analyses/complex_modes", "th-ep-linearize"),
    "analysis.mac": ("analyses/modal", "th-ep-mac"),
    "analysis.operating_shapes": ("analyses/transient", "th-fr-ods"),
    **_same("analysis.harmonic_analysis analysis.HarmonicResult", "analyses/harmonic", "th-fr-problem"),
    **_same("analysis.harmonic_settings analysis.HarmonicSettings", "analyses/harmonic", "th-fr-direct"),
    **_same("analysis.transient_analysis analysis.TransientResult analysis.TransientState", "analyses/transient",
            "th-ti-semidiscrete"),
    **_same("analysis.transient_settings analysis.TransientSettings", "analyses/transient", "th-ti-galpha"),
    # -- assembly
    "assembly.Assembler": ("solvers/index", "th-fe-assembly"),
    "assembly.DofMap": ("elements/index", "th-fe-dirichlet"),
    # -- doe
    **_same("doe.lhs doe.Design doe.Uniform doe.Normal doe.LogNormal doe.run", "analyses/design_of_experiments",
            "th-ip-doe"),
    **_same("doe.Results doe.Select doe.export doe.load", "analyses/design_of_experiments", None),
    # -- elements
    **_same("elements.reference_element elements.ReferenceElement", "elements/index", "th-fe-interpolation"),
    **_same("elements.hex8 elements.hex20 elements.tet4 elements.tet10 elements.solid", "elements/solids",
            "th-fe-element-matrices"),
    **_same("elements.quad4 elements.quad8 elements.tri3 elements.tri6", "elements/planar", "th-fe-planar"),
    "elements.beam": ("elements/beams_and_trusses", "th-se-beam"),
    "elements.shell": ("elements/shells", "th-se-shells"),
    "elements.discrete": ("elements/springs_and_masses", "th-se-discrete"),
    "elements.contact": ("models/contact", "th-ct-penalty"),
    "elements.materials": ("materials/index", "th-cl-energies"),
    **_same("elements.segment elements.surface", "models/supports_and_loads", "th-fe-loads"),
    # -- exchange
    **_same("exchange.read_deck exchange.write_deck exchange.DeckData exchange.ElementBlock exchange.UnsupportedCard",
            "mesh/files", None),
    **_same("exchange.read_scene exchange.write_scene exchange.Scene exchange.Field", "mesh/results", None),
    # -- integrators
    "integrators.GeneralizedAlpha": ("analyses/transient", "th-ti-galpha"),
    "integrators.CentralDifference": ("analyses/transient", "th-ti-central"),
    **_same("integrators.PathSteps integrators.SecondOrderState integrators.SecondOrderSystem integrators.StepSolution",
            "analyses/transient", "th-ti-diffrax"),
    # -- linalg
    **_same("linalg.factorize linalg.Factorization", "solvers/index", "th-la-backends"),
    **_same("linalg.SparseMatrix linalg.SparsePattern linalg.DenseFactorization", "solvers/index", "th-la-sparse"),
    **_same("linalg.backend_names linalg.get_backend linalg.register_backend linalg.SuperLU linalg.Pardiso",
            "solvers/index", "th-la-backends"),
    "linalg.SingularMatrixError": ("solvers/index", "th-la-singular"),
    "linalg.FactorizationEvictedError": ("solvers/index", "th-la-store"),
    # -- model
    **_same("model.Setup model.Structure", "models/index", "th-fe-assembly"),
    **_same("model.Mesh model.Boundary", "mesh/index", "th-fe-interpolation"),
    **_same("model.ProductTree model.Assembly model.Part model.PartDefinition model.Zone", "mesh/index", None),
    "model.ContactState": ("models/contact", "th-ct-outputs"),
    "model.MatrixModel": ("models/matrix_models", "th-ti-reduced"),
    "model.StressState": ("mesh/results", "th-fe-stress-recovery"),
    # -- the declarations of a setup
    "model.Setup.material": ("materials/index", "th-cl-energies"),
    "model.Setup.assign": ("materials/index", "th-cl-orthotropic"),
    "model.Setup.frame": ("models/supports_and_loads", "th-fe-connections"),
    "model.Setup.elements": ("elements/index", "th-fe-element-matrices"),
    "model.Setup.displacement": ("models/supports_and_loads", "th-fe-dirichlet"),
    **_same("model.Setup.force model.Setup.pressure model.Setup.gravity", "models/supports_and_loads", "th-fe-loads"),
    "model.Setup.spin": ("models/supports_and_loads", "th-fe-spin"),
    "model.Setup.initial_velocity": ("models/supports_and_loads", "th-ti-start"),
    "model.Setup.constraint": ("models/supports_and_loads", "th-fe-relations"),
    **_same("model.Setup.connection model.Setup.bond", "models/supports_and_loads", "th-fe-connections"),
    "model.Setup.rigid": ("models/contact", "th-ct-gap"),
    "model.Setup.contact": ("models/contact", "th-ct-problem"),
    "model.Setup.damping": ("materials/damping", "th-fe-damping"),
    "model.Setup.build": ("models/index", "th-fe-assembly"),
    **_same("model.Setup.copy model.Setup.to_mapping model.Setup.from_mapping", "models/index", None),
    "model.Setup.from_deck": ("mesh/files", None),
    # -- reduction
    **_same("reduction.reduce reduction.ReducedModel", "models/reduced_models", "th-rd-projection"),
    **_same("reduction.static_basis reduction.StaticBasis", "models/reduced_models", "th-rd-static-modes"),
    "reduction.concatenate_basis": ("models/reduced_models", "th-rd-concatenation"),
    "reduction.homotopy_basis": ("analyses/complex_modes", "th-ep-homotopy"),
    # -- view, log
    **_same("view.show view.shot view.film view.figure view.scene view.Style", "mesh/results", None),
    "view.mac_figure": ("analyses/modal", "th-ep-mac"),
    "log": ("models/index", None),
}


def topic(full: str) -> tuple[str, str | None] | None:
    """The entry of ``dyna_jax.<name>``, a function or a class (None for another object, a method in particular)."""
    name = full.removeprefix("dyna_jax.")
    parts = name.split(".")
    if parts[0] == "elements" and len(parts) == 3 and name not in TOPICS:
        name = ".".join(parts[:2])                          # a function of a module of ``elements``
    return TOPICS.get(name)
