"""Verification of dyna_jax against published benchmarks and exact solutions (task T13.1).

``python -m verification`` runs every case of the registry (`verification.registry`) and writes a report: the value
of dyna_jax, the reference and its source, the gap, the tolerance, the time and the device. Outside the library, like
`meshes/`, `oracle/` and `bench/`: it only uses the public API of ``dyna_jax``.

Adding a case (a later task: shells, beams, thermal, harmonic response...): create
``verification/cases_<subject>.py`` with a list ``CASES`` of `Case` (one per benchmark, its `Reference` values with
a key of ``SOURCES`` each, its `Level` meshes with a tolerance and the measured gap), and ``run(level) -> {quantity:
float}``. Nothing else changes: the registry finds the module (``pkgutil``), ``tests/test_verification.py`` turns
every level into a test and the report lists it.
A missing source goes into ``SOURCES`` of ``registry.py``. Only the published values are quoted, with their source:
never the text, the figures nor the meshes of a standard.
"""
