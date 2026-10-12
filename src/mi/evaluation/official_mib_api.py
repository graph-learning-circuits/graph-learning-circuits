"""Load the pinned MIB evaluation functions."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

from mi.evaluation.mib_official_source import (
    add_canonical_mib_to_path,
    canonical_mib_root,
)

MIB_OFFICIAL_PERCENTAGES = (
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.5,
    1,
)


def _load_canonical_module(name: str, relative_path: str) -> ModuleType:
    add_canonical_mib_to_path()
    expected = (canonical_mib_root() / relative_path).resolve()
    module_name = f"_gcl_canonical_mib_{expected.stem}"
    spec = spec_from_file_location(module_name, expected)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load the MIB module from {expected}.")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    observed = Path(str(module.__file__)).resolve()
    if observed != expected:
        raise RuntimeError(f"{name} did not load from the MIB submodule at {expected}.")
    return module


def load_official_mib_api() -> ModuleType:
    """Load a new copy of MIB's ``MIB_circuit_track/evaluation.py`` module."""
    return _load_canonical_module(
        "MIB_circuit_track.evaluation", "MIB_circuit_track/evaluation.py"
    )
