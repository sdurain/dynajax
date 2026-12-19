"""The registry of verification cases: `Reference`, `Level`, `Case`, `cases()` and `evaluate()`.

A case compares quantities of a dyna_jax model with published or exact values; its levels are meshes (a coarse one for
``tools/check.sh``, finer ones for ``--full`` or the report alone), each with its tolerances. See `verification`.
"""
from __future__ import annotations

import importlib
import pkgutil
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

#: The full citations (the keys are those of `Reference.source`).
SOURCES = {
    "NAFEMS-TNSB": "NAFEMS, The Standard NAFEMS Benchmarks, TNSB Rev. 3, 1990 (LE1, LE2, LE3, LE5, LE6, LE10)",
    "NAFEMS-R0015": "NAFEMS R0015, Selected Benchmarks for Natural Frequency Analysis, 1987 (FV12, FV13, FV15, "
                    "FV16, FV32, FV41, FV52)",
    "NAFEMS-R0016": "NAFEMS R0016, Selected Benchmarks for Forced Vibration, 1989 (test 21T)",
    "NAFEMS-R0094": "A. W. A. Konter, Advanced Finite Element Contact Benchmarks, NAFEMS R0094, 2006 (benchmark 1)",
    "Srinivas-1970": "S. Srinivas, C. V. Joga Rao, A. K. Rao, An exact analysis for vibration of simply-supported "
                     "homogeneous and laminated thick rectangular plates, J. Sound Vib. 12(2), 1970, 187-199",
    "Graff-1975": "K. F. Graff, Wave Motion in Elastic Solids, 1975, chapter 8 (the Rayleigh-Lamb equation)",
    "Johnson-1985": "K. L. Johnson, Contact Mechanics, Cambridge University Press, 1985, chapter 4 (Hertz)",
    "ANSYS-matrices": "the stiffness, mass and load matrices exported from an ANSYS model of the pin-disc "
                      "(simulation/data/macro/full, read as data by SciPy), its deck read as data",
    "hytwin_solver": "hytwin_solver (PyTorch, the code of hytwin): its matrices, frequencies and static displacement "
                     "on the same deck, exported by oracle/export_hytwin_reference.py",
    "SciPy-eigsh": "scipy.sparse.linalg.eigsh (ARPACK, shift-invert) on the exported matrices of ANSYS, a path that "
                   "shares nothing with dyna_jax",
    "thesis-pindisc": "the reduced model of the pin-disc code of the thesis, first frequency 760.62 Hz "
                      "(docs/decisions/2026-11-27-pin-disc.md)",
    "Abaqus-EX3": "the force-displacement curves simulated by Abaqus of the EX3 hole-bearing tests (HYTWIN_USECASES, "
                  "static_bolt/01_Force_Displacement.zip), read as data",
    "modal-superposition": "the exact modal superposition of the semi-discrete model (scipy.linalg.eigh, every mode)",
}
TIERS = ("fast", "slow", "report")
KINDS = ("static", "modal", "transient", "contact", "cross-code")


@dataclass(frozen=True)
class Reference:
    """A compared quantity: its reference value, unit, source (a key of `SOURCES`), the explanation of a known gap."""
    value: float
    unit: str
    source: str
    note: str = ""


@dataclass(frozen=True)
class Level:
    """A mesh of a case and its tolerances: ``tolerance`` {quantity: relative gap allowed (absolute for a zero
    reference)}, a quantity absent being reported, not verified; ``measured`` {quantity: "gap measured, date"}.
    A level of the tier ``report`` may carry tolerances: the report checks them (exit 1), the tests never run it."""
    name: str
    tier: str
    params: dict
    tolerance: dict
    measured: dict


@dataclass(frozen=True)
class Case:
    """A benchmark: ``run(level) -> {quantity: float}`` (the keys of ``references`` at least); ``needs``: the
    environment variables that must be set (else the case is skipped); ``device``: the device of a case that
    does not follow JAX's default (reported as the device of its rows).

    Two kinds of case have no ``run`` and no level (T13.2): ``covered_by`` (``"path::test"``), a comparison that a test
    of the repository already makes (the figure of its docstring in the ``note`` of the references); ``pending``,
    why a case is not comparable yet and which tasks will make it so. The report lists them apart."""
    name: str
    title: str
    kind: str
    references: dict
    levels: tuple = ()
    run: Callable | None = None
    needs: tuple = ()
    device: str = ""               # the device the case always runs on ("cpu": Lagrange contact), "" the default of JAX
    covered_by: str = ""
    pending: str = ""


@dataclass(frozen=True)
class Row:
    """One line of the report."""
    case: str
    level: str
    quantity: str
    reference: float
    value: float
    error: float
    tolerance: float | None
    passed: bool | None
    seconds: float
    device: str
    unit: str = ""
    source: str = ""
    note: str = ""
    tier: str = ""


def cases() -> list:
    """Every case of the modules ``verification/cases_*.py`` (their ``CASES``), names unique."""
    import verification

    found = []
    for module in sorted(pkgutil.iter_modules(verification.__path__), key=lambda m: m.name):
        if module.name.startswith("cases_"):
            found += list(importlib.import_module(f"verification.{module.name}").CASES)
    names = [case.name for case in found]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"verification cases with the same name: {duplicates}; rename one of them")
    return found


def validate(case: Case) -> None:
    """Raise a ValueError if ``case`` is badly formed (the source, the tolerances, the tiers, the measured gaps)."""
    if case.kind not in KINDS:
        raise ValueError(f"{case.name}: kind {case.kind!r} not in {KINDS}")
    if case.covered_by or case.pending:
        if case.covered_by and case.pending:
            raise ValueError(f"{case.name}: covered_by and pending are exclusive")
        if case.run is not None or case.levels:
            raise ValueError(f"{case.name}: a case covered by a test or pending has neither run nor levels")
    elif case.run is None or not case.levels:
        raise ValueError(f"{case.name}: a case needs a run and levels (or covered_by, or pending)")
    for quantity, reference in case.references.items():
        if reference.source not in SOURCES:
            raise ValueError(f"{case.name}.{quantity}: source {reference.source!r} is not a key of SOURCES")
    for level in case.levels:
        if level.tier not in TIERS:
            raise ValueError(f"{case.name}/{level.name}: tier {level.tier!r} not in {TIERS}")
        for quantity in level.tolerance:
            if quantity not in case.references:
                raise ValueError(f"{case.name}/{level.name}: tolerance on {quantity!r}, which has no reference")
            if quantity not in level.measured:
                raise ValueError(f"{case.name}/{level.name}: no measured gap for the verified {quantity!r}")


def missing_needs(case: Case) -> list:
    """The variables of ``case.needs`` that the environment lacks."""
    import os

    return [name for name in case.needs if not os.environ.get(name)]


def evaluate(case: Case, level: Level) -> list:
    """Run ``case`` at ``level``: one `Row` per reference quantity. ``seconds`` is the wall time of ``run`` (the
    compilation included), the same on every row; ``device`` the default backend of JAX."""
    import jax

    if case.run is None:
        raise ValueError(f"{case.name} has no run (covered by {case.covered_by or 'nothing'}, pending: "
                         f"{case.pending or 'no'}): there is nothing to evaluate")
    start = time.perf_counter()
    values = jax.block_until_ready(case.run(level))
    seconds = time.perf_counter() - start
    if level.tier != "fast":
        jax.clear_caches()
    rows = []
    for quantity, reference in case.references.items():
        if quantity not in values:
            raise KeyError(f"{case.name}: run did not give {quantity!r} (gave {sorted(values)})")
        value = float(values[quantity])
        error = value - reference.value if reference.value == 0.0 else value / reference.value - 1.0
        tolerance = level.tolerance.get(quantity)
        passed = None if tolerance is None else bool(abs(error) <= tolerance and np.isfinite(error))
        rows.append(Row(case.name, level.name, quantity, reference.value, value, float(error), tolerance, passed,
                        seconds, case.device or jax.default_backend(), reference.unit, reference.source, reference.note,
                        level.tier))
    return rows
