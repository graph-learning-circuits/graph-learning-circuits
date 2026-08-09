"""Origin-checked access to the pinned official InterpBench implementation.

Structural circuit evaluation and baseline-method execution use separate import
surfaces because only the baseline runners require the compatibility overlay.
Callers receive captured objects only after every dependency module and every
captured callable has been verified against its pinned submodule root.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import importlib
from importlib import metadata as importlib_metadata
import inspect
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping

import mi.compat  # noqa: F401 -- patch dependencies before InterpBench/IIT imports

from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_ENV,
    OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_PACKAGES,
)
from mi.utils.paths import get_repo_root


_OFFICIAL_DEPENDENCY_IMPORT_MODULES: Mapping[str, tuple[str, ...]] = {
    "submodules/acdc": (
        "acdc.TLACDCCorrespondence",
        "subnetwork_probing.masked_transformer",
        "subnetwork_probing.train",
    ),
    "submodules/auto-circuit": ("auto_circuit.data",),
    "submodules/iit": ("iit.utils.correspondence",),
    "submodules/interpbench": ("circuits_benchmark",),
    "submodules/tracr": ("tracr.rasp.rasp",),
}
_STRUCTURAL_DEPENDENCY_IMPORT_MODULES: Mapping[str, tuple[str, ...]] = {
    "submodules/acdc": ("acdc.TLACDCCorrespondence",),
    "submodules/auto-circuit": ("auto_circuit.utils.graph_utils",),
    "submodules/iit": ("iit.utils.correspondence",),
    "submodules/interpbench": (
        "circuits_benchmark.utils.auto_circuit_utils",
        "circuits_benchmark.utils.circuit.circuit_eval",
        "circuits_benchmark.utils.get_cases",
        "circuits_benchmark.utils.iit._acdc_utils",
        (
            "circuits_benchmark.utils.ll_model_loader."
            "interp_bench_model_loader"
        ),
        "circuits_benchmark.utils.ll_model_loader.ll_model_loader",
    ),
}
_OFFICIAL_DEPENDENCY_IMPORT_PREFIXES: Mapping[str, str] = {
    "acdc": "submodules/acdc",
    "subnetwork_probing": "submodules/acdc",
    "auto_circuit": "submodules/auto-circuit",
    "iit": "submodules/iit",
    "circuits_benchmark": "submodules/interpbench",
    "tracr": "submodules/tracr",
}


@dataclass(frozen=True)
class OfficialInterpBenchStructuralApi:
    """Captured structural evaluator objects from pinned worktrees."""

    model_loader_class: type
    base_model_loader_class: type
    get_cases: Callable[..., Any]
    patchable_model: Callable[..., Any]
    tl_acdc_correspondence_class: type
    build_circuit: Callable[..., Any]
    build_from_acdc_correspondence: Callable[..., Any]
    calculate_fpr_and_tpr: Callable[..., Any]
    evaluate_hypothesis_circuit: Callable[..., Any]
    prepare_circuit_for_evaluation: Callable[..., Any]
    get_gt_circuit: Callable[..., Any]


@dataclass(frozen=True)
class OfficialInterpBenchApi(OfficialInterpBenchStructuralApi):
    """Captured official runner and evaluator objects from pinned worktrees."""

    eap_config_class: type
    eap_runner_class: type
    acdc_config_class: type
    acdc_runner_class: type
    sp_config_class: type
    sp_runner_class: type


_STRUCTURAL_CAPTURED_FIELD_DEPENDENCY_PATHS: Mapping[str, str] = {
    "model_loader_class": "submodules/interpbench",
    "base_model_loader_class": "submodules/interpbench",
    "get_cases": "submodules/interpbench",
    "patchable_model": "submodules/auto-circuit",
    "tl_acdc_correspondence_class": "submodules/acdc",
    "build_circuit": "submodules/interpbench",
    "build_from_acdc_correspondence": "submodules/interpbench",
    "calculate_fpr_and_tpr": "submodules/interpbench",
    "evaluate_hypothesis_circuit": "submodules/interpbench",
    "prepare_circuit_for_evaluation": "submodules/interpbench",
    "get_gt_circuit": "submodules/interpbench",
}
_CAPTURED_FIELD_DEPENDENCY_PATHS: Mapping[str, str] = {
    **_STRUCTURAL_CAPTURED_FIELD_DEPENDENCY_PATHS,
    "eap_config_class": "submodules/interpbench",
    "eap_runner_class": "submodules/interpbench",
    "acdc_config_class": "submodules/interpbench",
    "acdc_runner_class": "submodules/interpbench",
    "sp_config_class": "submodules/interpbench",
    "sp_runner_class": "submodules/interpbench",
}


def load_official_interpbench_structural_api() -> OfficialInterpBenchStructuralApi:
    """Import and origin-check the overlay-free structural evaluator surface."""
    try:
        from acdc.TLACDCCorrespondence import TLACDCCorrespondence
        from auto_circuit.utils.graph_utils import patchable_model
        from circuits_benchmark.utils.auto_circuit_utils import build_circuit
        from circuits_benchmark.utils.circuit.circuit_eval import (
            build_from_acdc_correspondence,
            calculate_fpr_and_tpr,
            evaluate_hypothesis_circuit,
        )
        from circuits_benchmark.utils.circuit.prepare_circuit import (
            prepare_circuit_for_evaluation,
        )
        from circuits_benchmark.utils.get_cases import get_cases
        from circuits_benchmark.utils.iit._acdc_utils import get_gt_circuit
        from circuits_benchmark.utils.ll_model_loader.interp_bench_model_loader import (
            InterpBenchModelLoader,
        )
        from circuits_benchmark.utils.ll_model_loader.ll_model_loader import (
            LLModelLoader,
        )
    except ImportError as error:
        raise RuntimeError(
            "The pinned InterpBench structural dependencies are unavailable. "
            "Initialize InterpBench and its locked submodules before running "
            "official circuit evaluation."
        ) from error

    api = OfficialInterpBenchStructuralApi(
        model_loader_class=InterpBenchModelLoader,
        base_model_loader_class=LLModelLoader,
        get_cases=get_cases,
        patchable_model=patchable_model,
        tl_acdc_correspondence_class=TLACDCCorrespondence,
        build_circuit=build_circuit,
        build_from_acdc_correspondence=build_from_acdc_correspondence,
        calculate_fpr_and_tpr=calculate_fpr_and_tpr,
        evaluate_hypothesis_circuit=evaluate_hypothesis_circuit,
        prepare_circuit_for_evaluation=prepare_circuit_for_evaluation,
        get_gt_circuit=get_gt_circuit,
    )
    require_official_structural_dependency_import_origins(api=api)
    return api


def load_official_interpbench_api() -> OfficialInterpBenchApi:
    """Import and origin-check the complete pinned official API surface."""
    require_official_runtime_overlay()
    structural = load_official_interpbench_structural_api()
    try:
        from circuits_benchmark.commands.algorithms.acdc import ACDCRunner
        from circuits_benchmark.commands.algorithms.eap import EAPConfig, EAPRunner
        from circuits_benchmark.commands.algorithms.legacy_acdc import ACDCConfig
        from circuits_benchmark.commands.algorithms.sp import SPConfig, SPRunner
    except ImportError as error:
        raise RuntimeError(
            "The pinned InterpBench dependencies are unavailable. Initialize "
            "InterpBench and its locked submodules before running official code."
        ) from error

    api = OfficialInterpBenchApi(
        eap_config_class=EAPConfig,
        eap_runner_class=EAPRunner,
        acdc_config_class=ACDCConfig,
        acdc_runner_class=ACDCRunner,
        sp_config_class=SPConfig,
        sp_runner_class=SPRunner,
        **{
            field.name: getattr(structural, field.name)
            for field in fields(structural)
        },
    )
    require_official_dependency_import_origins(api=api)
    return api


def require_official_runtime_overlay() -> dict[str, str]:
    """Require the process-local dependency overlay used by official code."""
    configured = os.environ.get(OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_ENV, "").strip()
    if not configured:
        raise _official_runtime_overlay_error("The overlay path is not configured.")
    try:
        overlay_root = Path(configured).expanduser().resolve(strict=True)
    except OSError as error:
        raise _official_runtime_overlay_error(
            "The configured overlay path does not exist."
        ) from error
    if not overlay_root.is_dir():
        raise _official_runtime_overlay_error(
            "The configured overlay path is not a directory."
        )

    observed_versions: dict[str, str] = {}
    for (
        package_name,
        expected_version,
    ) in OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_PACKAGES.items():
        try:
            module = importlib.import_module(package_name)
            distribution = importlib_metadata.distribution(package_name)
            module_origin = Path(module.__file__).resolve()
            distribution_root = Path(distribution.locate_file("")).resolve()
            module_origin.relative_to(overlay_root)
            if distribution_root != overlay_root:
                raise ValueError("distribution root does not equal overlay root")
        except (
            AttributeError,
            ImportError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            raise _official_runtime_overlay_error(
                f"Package {package_name!r} was not imported from the configured "
                "overlay."
            ) from error
        observed_version = distribution.version
        if observed_version != expected_version:
            raise _official_runtime_overlay_error(
                f"Package {package_name!r} has version {observed_version!r}; "
                f"expected {expected_version!r}."
            )
        observed_versions[package_name] = observed_version
    return observed_versions


def _official_runtime_overlay_error(detail: str) -> RuntimeError:
    requirements_path = "requirements/official-interpbench-runtime-overlay.txt"
    return RuntimeError(
        "The official InterpBench runtime requires its isolated dependency overlay. "
        f"{detail} Install the hash-locked packages from {requirements_path!r} into "
        f"a separate target, set {OFFICIAL_INTERPBENCH_RUNTIME_OVERLAY_ENV}, and "
        "place that target first on PYTHONPATH for only the official process."
    )


def require_official_dependency_import_origins(
    *,
    api: OfficialInterpBenchApi | None = None,
) -> None:
    """Reject installed, shadowed, or mixed copies of pinned dependencies."""
    _require_dependency_import_origins(
        api=api,
        dependency_import_modules=_OFFICIAL_DEPENDENCY_IMPORT_MODULES,
        captured_field_dependency_paths=_CAPTURED_FIELD_DEPENDENCY_PATHS,
    )


def require_official_structural_dependency_import_origins(
    *,
    api: OfficialInterpBenchStructuralApi,
) -> None:
    """Reject shadowed dependencies from the structural evaluator surface."""
    _require_dependency_import_origins(
        api=api,
        dependency_import_modules=_STRUCTURAL_DEPENDENCY_IMPORT_MODULES,
        captured_field_dependency_paths=(
            _STRUCTURAL_CAPTURED_FIELD_DEPENDENCY_PATHS
        ),
    )


def _require_dependency_import_origins(
    *,
    api: OfficialInterpBenchStructuralApi | OfficialInterpBenchApi | None,
    dependency_import_modules: Mapping[str, tuple[str, ...]],
    captured_field_dependency_paths: Mapping[str, str],
) -> None:
    repo_root = get_repo_root().resolve()
    loaded_modules: dict[str, tuple[Any, str]] = {}
    for dependency_path, module_names in dependency_import_modules.items():
        for module_name in module_names:
            loaded_modules[module_name] = (
                importlib.import_module(module_name),
                dependency_path,
            )
    for module_name, module in _loaded_dependency_modules():
        dependency_path = next(
            (
                path
                for prefix, path in _OFFICIAL_DEPENDENCY_IMPORT_PREFIXES.items()
                if module_name == prefix or module_name.startswith(f"{prefix}.")
            ),
            None,
        )
        if dependency_path is not None and module is not None:
            loaded_modules.setdefault(module_name, (module, dependency_path))

    for module_name, (module, dependency_path) in sorted(loaded_modules.items()):
        _require_origin_within(
            module,
            expected_root=(repo_root / dependency_path).resolve(),
            context=f"Official dependency module {module_name!r}",
            dependency_path=dependency_path,
            include_package_paths=True,
        )

    if api is None:
        return
    api_field_names = {field.name for field in fields(api)}
    if api_field_names != set(captured_field_dependency_paths):
        raise RuntimeError(
            "The captured official API surface and origin-check contract disagree."
        )
    for field_name, dependency_path in captured_field_dependency_paths.items():
        captured = getattr(api, field_name)
        _require_origin_within(
            captured,
            expected_root=(repo_root / dependency_path).resolve(),
            context=f"Captured official callable {field_name!r}",
            dependency_path=dependency_path,
            include_package_paths=False,
        )


def official_api_origin_manifest(
    api: OfficialInterpBenchStructuralApi | OfficialInterpBenchApi,
) -> dict[str, dict[str, str]]:
    """Return repository-relative origins for an already checked API capture."""
    field_names = {field.name for field in fields(api)}
    if field_names == set(_STRUCTURAL_CAPTURED_FIELD_DEPENDENCY_PATHS):
        captured_field_dependency_paths = (
            _STRUCTURAL_CAPTURED_FIELD_DEPENDENCY_PATHS
        )
        require_official_structural_dependency_import_origins(api=api)
    elif field_names == set(_CAPTURED_FIELD_DEPENDENCY_PATHS):
        captured_field_dependency_paths = _CAPTURED_FIELD_DEPENDENCY_PATHS
        require_official_dependency_import_origins(api=api)
    else:
        raise RuntimeError(
            "The captured official API surface has no origin-check contract."
        )
    repo_root = get_repo_root().resolve()
    manifest: dict[str, dict[str, str]] = {}
    for field_name, dependency_path in captured_field_dependency_paths.items():
        captured = getattr(api, field_name)
        raw_origin = inspect.getsourcefile(captured)
        if not isinstance(raw_origin, str) or not raw_origin:
            raise RuntimeError(
                f"Captured official callable {field_name!r} has no source origin."
            )
        resolved_origin = Path(raw_origin).resolve()
        try:
            relative_origin = resolved_origin.relative_to(repo_root)
        except ValueError as error:
            raise RuntimeError(
                f"Captured official callable {field_name!r} lies outside the "
                "superproject."
            ) from error
        manifest[field_name] = {
            "dependency_worktree": dependency_path,
            "source_path": relative_origin.as_posix(),
        }
    return manifest


def _require_origin_within(
    value: Any,
    *,
    expected_root: Path,
    context: str,
    dependency_path: str,
    include_package_paths: bool,
) -> None:
    origins: list[Path] = []
    raw_origin = getattr(value, "__file__", None)
    if raw_origin is None and not inspect.ismodule(value):
        raw_origin = inspect.getsourcefile(value)
    if raw_origin is not None:
        if not isinstance(raw_origin, str) or not raw_origin:
            raise RuntimeError(f"{context} has an invalid file origin.")
        try:
            origins.append(Path(raw_origin).resolve())
        except (OSError, ValueError) as error:
            raise RuntimeError(f"{context} has an invalid file origin.") from error
    raw_search_path = (
        getattr(value, "__path__", None) if include_package_paths else None
    )
    if raw_search_path is not None:
        try:
            search_origins = tuple(Path(path).resolve() for path in raw_search_path)
        except (OSError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"{context} has an invalid package-search-path origin."
            ) from error
        if not search_origins:
            raise RuntimeError(f"{context} has an empty package-search-path origin.")
        origins.extend(search_origins)
    if not origins:
        raise RuntimeError(f"{context} has no inspectable origin.")
    for origin in origins:
        try:
            origin.relative_to(expected_root)
        except ValueError as error:
            raise RuntimeError(
                f"{context} was imported from outside the pinned "
                f"{dependency_path} worktree."
            ) from error


def _loaded_dependency_modules() -> tuple[tuple[str, Any], ...]:
    return tuple(sys.modules.items())


__all__ = [
    "OfficialInterpBenchApi",
    "OfficialInterpBenchStructuralApi",
    "load_official_interpbench_api",
    "load_official_interpbench_structural_api",
    "official_api_origin_manifest",
]
