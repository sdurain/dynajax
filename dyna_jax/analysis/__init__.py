"""Analyses (the structural schemes of the transient analysis are in `dyna_jax.integrators`, private):

* modal analysis on matrices, sparse (a structure: ``structure.stiffness()``, ``structure.mass()``) or dense (a
  reduced model: ``reduction.reduce(basis, K)``): ``modal_analysis(K, M, n_modes, *, C=None, settings=None,
  cache=None)`` ->
  ``ModalResult`` (eigenvalues, modes, frequencies, and the scale of the spectrum, ``spectrum_scale``: the default
  shift, a threshold for rigid-body modes). Its settings are checked without the matrices by ``modal_settings``,
  whose result ``modal_analysis(..., settings=)`` takes (the choices ``METHODS``, ``NORMALIZATIONS`` and the size
  limit ``DENSE_LIMIT`` of the dense method on sparse matrices). With a damping ``C`` (``structure.damping()``) or
  ``modal_settings(symmetric=False)`` (unsymmetric K, C, M), the complex modes of (lambda^2 M + lambda C + K) phi =
  0: lambda = sigma + i omega (the growth rate sigma, unstable when positive), the right and the left modes
  (``ModalResult.left_modes``), by the methods ``COMPLEX_METHODS``, differentiable;
* the static equilibrium of a `model.Structure` (``static_analysis(structure, values=None, path=None, start=None)``
  -> ``StaticResult``, which keeps the values and the path given): its declared forces, pressures, gravities, imposed
  displacements and contacts, and the reactions, by Newton-CG (optimistix and lineax), with the choices
  ``PRECONDITIONERS``; in one increment from rest, or along a load path (named values with a leading axis of
  increments, a ``lax.scan``: the result stacked on that axis); from rest, or from a state whose friction has a
  history (``start``: a ``TransientState`` or a ``StaticResult``);
* the equations of motion linearized about a static equilibrium (``linearize(structure, start, values=None, *,
  lumped=False, slip_damping=False, friction=True, basis=None)`` -> ``LinearizedSystem``): the prestressed tangent
  K_T, M_T and C_T on the free dofs, contact included (its closed pairs stuck, or sliding steadily under a drive: not
  symmetric; the contacts of methods ``"lagrange"`` and ``"augmented"`` bonded, eliminated at a fixed size; with
  ``slip_damping=True``, the damping of the friction across the sliding, mu N / |PV| per pair, in C_T; with
  ``friction=False``, the nominal problem of the method ``"homotopy"``), whose modes (``modal_analysis``) are the
  prestressed modes, real or complex; ``LinearizedSystem.free_dofs`` gives the physical motion of a mode; of a
  ``reduction.ReducedModel`` too (dense, on its coordinates); with ``basis=V``, projected on motions of the free dofs
  built once (``reduction.homotopy_basis``: the reduced CEA of a sweep). The complex eigenvalue analysis (CEA) of a
  sliding contact is the chain ``static_analysis`` -> ``linearize`` -> ``modal_analysis(..., C=,
  settings=modal_settings(symmetric=False))``: a mode with Re lambda > 0 grows (the docstring of the module
  ``linearized``);
* the analyses of a reduced model (`reduction.ReducedModel`, ``reduction.reduce(basis, structure)``: its basis built
  by ``modal_analysis(K, M, n, cache=)``, ``reduction.static_basis`` and ``reduction.concatenate_basis``), which
  ``static_analysis``, ``transient_analysis`` and ``linearize`` take in place of the structure (its live values:
  loads, imposed displacements, friction, gap, penalty, drive, rigid bodies; the values of K, M and C frozen);
* the analyses of matrices given without a mesh (`model.MatrixModel(K, M, C=None, *, loads=None)`, task TR3), which
  ``transient_analysis`` (generalized-alpha, its step matrix factorized once per step size; the solvers of Diffrax
  on the first-order form) and ``static_analysis`` (K u = f) take in place of the structure, their named values the
  scales ``"<name>.scale"`` of the loads; ``harmonic_analysis``, ``linearize`` and ``reduction.reduce`` refuse it,
  saying what to do on its matrices;
* the transient analysis of a `model.Structure` (``transient_analysis(structure, values, path, start=None, *,
  settings=None, correction=None, observe=None)`` -> ``TransientResult``): its motion at the instants of
  ``path["time"]`` by generalized-alpha written as a Diffrax solver, from the start of the setup, a
  ``StaticResult``, a ``TransientState`` (an exact restart) or data; its settings checked and JSON-ready by
  ``transient_settings`` (``TransientSettings``; the choices ``SCHEMES``, ``DERIVATIVES``, ``MASSES``);
* the harmonic analysis of a `model.Structure` (``harmonic_analysis(structure, values, path, *, inputs=None,
  settings=None, observe=None)`` -> ``HarmonicResult``): its steady response, complex, at the frequencies of
  ``path["frequency"]`` (Hz) to its declared loads with their phases, Z(omega) = K - omega^2 M + i omega C solved
  at each frequency, the transfer functions of several inputs with one factorization per frequency; its settings
  checked and JSON-ready by ``harmonic_settings`` (``HarmonicSettings``; the choices ``HARMONIC_METHODS``,
  ``HARMONIC_SOLVERS``);
* the modal assurance criterion of two sets of modes (``mac(a, b=None)`` -> [m_a, m_b], real; ``b`` None: the
  AutoMAC of ``a``), drawn by ``view.mac_figure`` in the format ``mac-squares`` (task T02.13);
* the operating deflection shapes of a transient (``operating_shapes(structure, result, *, window=None, band=None,
  count=1)`` -> ``ModalResult``): the complex amplitudes of its displacement at the peaks of its spectrum over a
  window (Hann), which ``view.scene``, ``view.film`` and ``mac`` take as complex modes (task T02.14).

An analysis that needs the residual (nonlinear contact, imposed displacements, reactions) takes a structure and
its values (``static_analysis``, ``transient_analysis``: the one command of the time, task TR1); a linear analysis
takes operators (``modal_analysis(K, M)``, ``reduction.reduce(basis, A)``). The time of matrices is the same command
on a `model.MatrixModel` (decision ``2026-12-04-matrix-model``: a structure without a mesh, its values the scales of
its loads). A linear system on matrices is solved by
``dyna_jax.linalg.factorize(K).solve(f)``: the linear static response of a structure without contact is
``factorize(structure.stiffness()).solve(structure.load())`` (the load holds the term of the imposed
displacements), on the free dofs.
"""
from dyna_jax.analysis.harmonic import (HARMONIC_METHODS, HARMONIC_SOLVERS, HarmonicResult, HarmonicSettings,
                                        harmonic_analysis, harmonic_settings)
from dyna_jax.analysis.modal import NORMALIZATIONS, ModalResult, modal_analysis, modal_settings
from dyna_jax.analysis.static import PRECONDITIONERS, StaticResult, static_analysis
from dyna_jax.analysis.transient import (DERIVATIVES, MASSES, SCHEMES, TransientResult, TransientSettings,
                                         TransientState, transient_analysis, transient_settings)
from dyna_jax.analysis.linearized import LinearizedSystem, linearize
from dyna_jax.analysis._mac import mac
from dyna_jax.analysis._ods import operating_shapes
from dyna_jax.linalg.eigen import COMPLEX_METHODS, DENSE_LIMIT, METHODS

__all__ = ["COMPLEX_METHODS", "DENSE_LIMIT", "DERIVATIVES", "HARMONIC_METHODS", "HARMONIC_SOLVERS", "MASSES",
           "METHODS", "NORMALIZATIONS", "PRECONDITIONERS", "SCHEMES", "HarmonicResult", "HarmonicSettings",
           "LinearizedSystem", "ModalResult", "StaticResult", "TransientResult", "TransientSettings",
           "TransientState", "harmonic_analysis", "harmonic_settings", "linearize", "mac", "modal_analysis",
           "modal_settings", "operating_shapes", "static_analysis", "transient_analysis", "transient_settings"]
