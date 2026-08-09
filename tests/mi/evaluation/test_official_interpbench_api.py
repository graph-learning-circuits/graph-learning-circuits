from __future__ import annotations

import builtins
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import pytest

from mi.evaluation import official_interpbench_api as official_api


def _pinned_modules(
    repo_root: Path,
    dependency_import_modules: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, object]:
    modules: dict[str, object] = {}
    for (
        dependency_path,
        module_names,
    ) in (
        dependency_import_modules
        or official_api._OFFICIAL_DEPENDENCY_IMPORT_MODULES
    ).items():
        for module_name in module_names:
            module = ModuleType(module_name)
            module.__file__ = str(
                repo_root / dependency_path / f"{module_name.replace('.', '_')}.py"
            )
            modules[module_name] = module
    for (
        package_name,
        dependency_path,
    ) in official_api._OFFICIAL_DEPENDENCY_IMPORT_PREFIXES.items():
        module = ModuleType(package_name)
        module.__path__ = [str(repo_root / dependency_path / package_name)]
        modules[package_name] = module
    return modules


def _captured_api() -> tuple[official_api.OfficialInterpBenchApi, dict[int, str]]:
    captured: dict[str, object] = {}
    origins: dict[int, str] = {}
    for (
        field_name,
        dependency_path,
    ) in official_api._CAPTURED_FIELD_DEPENDENCY_PATHS.items():
        value = type(f"Captured_{field_name}", (), {})
        captured[field_name] = value
        origins[id(value)] = dependency_path
    return official_api.OfficialInterpBenchApi(**captured), origins


def _captured_structural_api() -> tuple[
    official_api.OfficialInterpBenchStructuralApi,
    dict[int, str],
]:
    captured: dict[str, object] = {}
    origins: dict[int, str] = {}
    for (
        field_name,
        dependency_path,
    ) in official_api._STRUCTURAL_CAPTURED_FIELD_DEPENDENCY_PATHS.items():
        value = type(f"Captured_{field_name}", (), {})
        captured[field_name] = value
        origins[id(value)] = dependency_path
    return official_api.OfficialInterpBenchStructuralApi(**captured), origins


def _patch_pinned_origin_environment(
    *,
    monkeypatch: pytest.MonkeyPatch,
    repo_root: Path,
    modules: dict[str, object],
    captured_origins: dict[int, str],
) -> None:
    monkeypatch.setattr(official_api, "get_repo_root", lambda: repo_root)
    monkeypatch.setattr(
        official_api.importlib,
        "import_module",
        lambda module_name: modules[module_name],
    )
    monkeypatch.setattr(
        official_api,
        "_loaded_dependency_modules",
        lambda: tuple(modules.items()),
    )
    monkeypatch.setattr(
        official_api.inspect,
        "getsourcefile",
        lambda value: str(
            repo_root / captured_origins[id(value)] / f"captured_{value.__name__}.py"
        ),
    )


def test_origin_guard_accepts_every_captured_callable_from_pinned_worktrees(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    modules = _pinned_modules(repo_root)
    api, origins = _captured_api()
    _patch_pinned_origin_environment(
        monkeypatch=monkeypatch,
        repo_root=repo_root,
        modules=modules,
        captured_origins=origins,
    )

    official_api.require_official_dependency_import_origins(api=api)


def test_structural_origin_guard_uses_only_structural_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    modules = _pinned_modules(
        repo_root,
        official_api._STRUCTURAL_DEPENDENCY_IMPORT_MODULES,
    )
    api, origins = _captured_structural_api()
    _patch_pinned_origin_environment(
        monkeypatch=monkeypatch,
        repo_root=repo_root,
        modules=modules,
        captured_origins=origins,
    )

    official_api.require_official_structural_dependency_import_origins(api=api)


def test_structural_loader_does_not_require_runtime_overlay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {
        name: type(name, (), {})
        for name in (
            "TLACDCCorrespondence",
            "patchable_model",
            "build_circuit",
            "build_from_acdc_correspondence",
            "calculate_fpr_and_tpr",
            "evaluate_hypothesis_circuit",
            "prepare_circuit_for_evaluation",
            "get_cases",
            "get_gt_circuit",
            "InterpBenchModelLoader",
            "LLModelLoader",
        )
    }
    fake_modules = {
        "acdc.TLACDCCorrespondence": {
            "TLACDCCorrespondence": captured["TLACDCCorrespondence"]
        },
        "auto_circuit.utils.graph_utils": {
            "patchable_model": captured["patchable_model"]
        },
        "circuits_benchmark.utils.auto_circuit_utils": {
            "build_circuit": captured["build_circuit"]
        },
        "circuits_benchmark.utils.circuit.circuit_eval": {
            "build_from_acdc_correspondence": captured[
                "build_from_acdc_correspondence"
            ],
            "calculate_fpr_and_tpr": captured["calculate_fpr_and_tpr"],
            "evaluate_hypothesis_circuit": captured[
                "evaluate_hypothesis_circuit"
            ],
        },
        "circuits_benchmark.utils.circuit.prepare_circuit": {
            "prepare_circuit_for_evaluation": captured[
                "prepare_circuit_for_evaluation"
            ]
        },
        "circuits_benchmark.utils.get_cases": {
            "get_cases": captured["get_cases"]
        },
        "circuits_benchmark.utils.iit._acdc_utils": {
            "get_gt_circuit": captured["get_gt_circuit"]
        },
        (
            "circuits_benchmark.utils.ll_model_loader."
            "interp_bench_model_loader"
        ): {"InterpBenchModelLoader": captured["InterpBenchModelLoader"]},
        "circuits_benchmark.utils.ll_model_loader.ll_model_loader": {
            "LLModelLoader": captured["LLModelLoader"]
        },
    }
    original_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in fake_modules:
            module = ModuleType(name)
            for attribute, value in fake_modules[name].items():
                setattr(module, attribute, value)
            return module
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(
        official_api,
        "require_official_runtime_overlay",
        lambda: pytest.fail("The structural loader must not require the overlay."),
    )
    monkeypatch.setattr(
        official_api,
        "require_official_structural_dependency_import_origins",
        lambda *, api: None,
    )

    observed = official_api.load_official_interpbench_structural_api()

    expected = {
        "model_loader_class": captured["InterpBenchModelLoader"],
        "base_model_loader_class": captured["LLModelLoader"],
        "get_cases": captured["get_cases"],
        "patchable_model": captured["patchable_model"],
        "tl_acdc_correspondence_class": captured["TLACDCCorrespondence"],
        "build_circuit": captured["build_circuit"],
        "build_from_acdc_correspondence": captured[
            "build_from_acdc_correspondence"
        ],
        "calculate_fpr_and_tpr": captured["calculate_fpr_and_tpr"],
        "evaluate_hypothesis_circuit": captured[
            "evaluate_hypothesis_circuit"
        ],
        "prepare_circuit_for_evaluation": captured[
            "prepare_circuit_for_evaluation"
        ],
        "get_gt_circuit": captured["get_gt_circuit"],
    }
    assert {
        field_name: getattr(observed, field_name)
        for field_name in official_api._STRUCTURAL_CAPTURED_FIELD_DEPENDENCY_PATHS
    } == expected


def test_complete_loader_retains_runtime_overlay_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    structural, _ = _captured_structural_api()
    overlay_calls: list[bool] = []
    runner_fields = {
        "EAPConfig": type("EAPConfig", (), {}),
        "EAPRunner": type("EAPRunner", (), {}),
        "ACDCConfig": type("ACDCConfig", (), {}),
        "ACDCRunner": type("ACDCRunner", (), {}),
        "SPConfig": type("SPConfig", (), {}),
        "SPRunner": type("SPRunner", (), {}),
    }
    fake_modules = {
        "circuits_benchmark.commands.algorithms.acdc": {
            "ACDCRunner": runner_fields["ACDCRunner"]
        },
        "circuits_benchmark.commands.algorithms.eap": {
            "EAPConfig": runner_fields["EAPConfig"],
            "EAPRunner": runner_fields["EAPRunner"],
        },
        "circuits_benchmark.commands.algorithms.legacy_acdc": {
            "ACDCConfig": runner_fields["ACDCConfig"]
        },
        "circuits_benchmark.commands.algorithms.sp": {
            "SPConfig": runner_fields["SPConfig"],
            "SPRunner": runner_fields["SPRunner"],
        },
    }
    original_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in fake_modules:
            module = ModuleType(name)
            for attribute, value in fake_modules[name].items():
                setattr(module, attribute, value)
            return module
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(
        official_api,
        "require_official_runtime_overlay",
        lambda: overlay_calls.append(True),
    )
    monkeypatch.setattr(
        official_api,
        "load_official_interpbench_structural_api",
        lambda: structural,
    )
    monkeypatch.setattr(
        official_api,
        "require_official_dependency_import_origins",
        lambda *, api: None,
    )

    observed = official_api.load_official_interpbench_api()

    assert overlay_calls == [True]
    assert observed.eap_runner_class is runner_fields["EAPRunner"]


def test_origin_guard_rejects_shadowed_captured_official_callable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    modules = _pinned_modules(repo_root)
    api, origins = _captured_api()
    _patch_pinned_origin_environment(
        monkeypatch=monkeypatch,
        repo_root=repo_root,
        modules=modules,
        captured_origins=origins,
    )
    shadowed = api.calculate_fpr_and_tpr
    original_getsourcefile = official_api.inspect.getsourcefile
    monkeypatch.setattr(
        official_api.inspect,
        "getsourcefile",
        lambda value: (
            str(tmp_path / "site-packages" / "shadow_eval.py")
            if value is shadowed
            else original_getsourcefile(value)
        ),
    )

    with pytest.raises(RuntimeError, match="Captured official callable.*outside"):
        official_api.require_official_dependency_import_origins(api=api)


@pytest.mark.parametrize(
    "module_name",
    [
        "subnetwork_probing",
        "subnetwork_probing.masked_transformer",
        "subnetwork_probing.shadow_child",
    ],
)
def test_origin_guard_rejects_subnetwork_probing_shadow_imports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
) -> None:
    repo_root = tmp_path / "repo"
    modules = _pinned_modules(repo_root)
    shadow_path = tmp_path / "site-packages" / module_name.replace(".", "/")
    shadow = ModuleType(module_name)
    if module_name == "subnetwork_probing":
        shadow.__path__ = [str(shadow_path)]
    else:
        shadow.__file__ = str(shadow_path.with_suffix(".py"))
    modules[module_name] = shadow
    monkeypatch.setattr(official_api, "get_repo_root", lambda: repo_root)
    monkeypatch.setattr(
        official_api.importlib,
        "import_module",
        lambda required_name: modules[required_name],
    )
    monkeypatch.setattr(
        official_api,
        "_loaded_dependency_modules",
        lambda: tuple(modules.items()),
    )

    with pytest.raises(RuntimeError, match="outside the pinned submodules/acdc"):
        official_api.require_official_dependency_import_origins()
