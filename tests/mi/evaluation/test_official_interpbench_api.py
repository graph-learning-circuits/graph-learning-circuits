from __future__ import annotations

import builtins
from dataclasses import fields
from types import ModuleType

import pytest

from mi.evaluation import official_interpbench_api as official_api


def _install_fake_official_imports(
    monkeypatch: pytest.MonkeyPatch,
    fake_modules: dict[str, dict[str, object]],
) -> None:
    """Replace imports of the given InterpBench modules with fake modules."""
    original_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in fake_modules:
            module = ModuleType(name)
            for attribute, value in fake_modules[name].items():
                setattr(module, attribute, value)
            return module
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def _structural_field_names() -> tuple[str, ...]:
    return tuple(
        field.name for field in fields(official_api.OfficialInterpBenchStructuralApi)
    )


def _captured_structural_api() -> official_api.OfficialInterpBenchStructuralApi:
    """Return a circuit evaluation API whose fields are distinct placeholder classes."""
    return official_api.OfficialInterpBenchStructuralApi(
        **{
            field_name: type(f"Captured_{field_name}", (), {})
            for field_name in _structural_field_names()
        }
    )


def test_structural_loader_captures_the_pinned_official_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {
        name: type(name, (), {})
        for name in (
            "TLACDCCorrespondence",
            "patchable_model",
            "build_circuit",
            "Circuit",
            "build_from_acdc_correspondence",
            "calculate_fpr_and_tpr",
            "evaluate_hypothesis_circuit",
            "CircuitNode",
            "prepare_circuit_for_evaluation",
            "get_cases",
            "get_gt_circuit",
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
        "circuits_benchmark.utils.circuit.circuit": {"Circuit": captured["Circuit"]},
        "circuits_benchmark.utils.circuit.circuit_eval": {
            "build_from_acdc_correspondence": captured[
                "build_from_acdc_correspondence"
            ],
            "calculate_fpr_and_tpr": captured["calculate_fpr_and_tpr"],
            "evaluate_hypothesis_circuit": captured["evaluate_hypothesis_circuit"],
        },
        "circuits_benchmark.utils.circuit.circuit_node": {
            "CircuitNode": captured["CircuitNode"]
        },
        "circuits_benchmark.utils.circuit.prepare_circuit": {
            "prepare_circuit_for_evaluation": captured["prepare_circuit_for_evaluation"]
        },
        "circuits_benchmark.utils.get_cases": {"get_cases": captured["get_cases"]},
        "circuits_benchmark.utils.iit._acdc_utils": {
            "get_gt_circuit": captured["get_gt_circuit"]
        },
    }
    _install_fake_official_imports(monkeypatch, fake_modules)

    observed = official_api.load_official_interpbench_structural_api()

    expected = {
        "get_cases": captured["get_cases"],
        "patchable_model": captured["patchable_model"],
        "tl_acdc_correspondence_class": captured["TLACDCCorrespondence"],
        "circuit_class": captured["Circuit"],
        "circuit_node_class": captured["CircuitNode"],
        "build_circuit": captured["build_circuit"],
        "build_from_acdc_correspondence": captured["build_from_acdc_correspondence"],
        "calculate_fpr_and_tpr": captured["calculate_fpr_and_tpr"],
        "evaluate_hypothesis_circuit": captured["evaluate_hypothesis_circuit"],
        "prepare_circuit_for_evaluation": captured["prepare_circuit_for_evaluation"],
        "get_gt_circuit": captured["get_gt_circuit"],
    }
    assert {
        field_name: getattr(observed, field_name)
        for field_name in _structural_field_names()
    } == expected


def test_complete_loader_extends_the_structural_surface_with_the_runners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    structural = _captured_structural_api()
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
    _install_fake_official_imports(monkeypatch, fake_modules)
    monkeypatch.setattr(
        official_api,
        "load_official_interpbench_structural_api",
        lambda: structural,
    )

    observed = official_api.load_official_interpbench_api()

    assert observed.eap_config_class is runner_fields["EAPConfig"]
    assert observed.eap_runner_class is runner_fields["EAPRunner"]
    assert observed.acdc_config_class is runner_fields["ACDCConfig"]
    assert observed.acdc_runner_class is runner_fields["ACDCRunner"]
    assert observed.sp_config_class is runner_fields["SPConfig"]
    assert observed.sp_runner_class is runner_fields["SPRunner"]
    assert {
        field_name: getattr(observed, field_name)
        for field_name in _structural_field_names()
    } == {
        field_name: getattr(structural, field_name)
        for field_name in _structural_field_names()
    }


def test_eap_loader_does_not_import_unrelated_baseline_runners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    structural = _captured_structural_api()
    eap_config = type("EAPConfig", (), {})
    eap_runner = type("EAPRunner", (), {})
    _install_fake_official_imports(
        monkeypatch,
        {
            "circuits_benchmark.commands.algorithms.eap": {
                "EAPConfig": eap_config,
                "EAPRunner": eap_runner,
            },
        },
    )
    monkeypatch.setattr(
        official_api,
        "load_official_interpbench_structural_api",
        lambda: structural,
    )

    observed = official_api.load_official_interpbench_api("eap")

    assert observed.eap_config_class is eap_config
    assert observed.eap_runner_class is eap_runner
    assert observed.acdc_config_class is None
    assert observed.acdc_runner_class is None
    assert observed.sp_config_class is None
    assert observed.sp_runner_class is None
