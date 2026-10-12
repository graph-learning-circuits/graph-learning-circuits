"""Load InterpBench's circuit evaluation functions and baseline runners.

Loading the circuit evaluation functions does not import the baseline runners.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

# Patch dependencies before importing InterpBench and IIT.
import mi.compat  # noqa: F401


@dataclass(frozen=True)
class OfficialInterpBenchStructuralApi:
    """InterpBench functions and classes that evaluate circuits against the ground-truth circuit."""

    get_cases: Callable[..., Any]
    patchable_model: Callable[..., Any]
    tl_acdc_correspondence_class: type
    circuit_class: type
    circuit_node_class: type
    build_circuit: Callable[..., Any]
    build_from_acdc_correspondence: Callable[..., Any]
    calculate_fpr_and_tpr: Callable[..., Any]
    evaluate_hypothesis_circuit: Callable[..., Any]
    prepare_circuit_for_evaluation: Callable[..., Any]
    get_gt_circuit: Callable[..., Any]


@dataclass(frozen=True)
class OfficialInterpBenchApi(OfficialInterpBenchStructuralApi):
    """InterpBench baseline runners and circuit evaluation functions."""

    eap_config_class: type | None
    eap_runner_class: type | None
    acdc_config_class: type | None
    acdc_runner_class: type | None
    sp_config_class: type | None
    sp_runner_class: type | None


def load_official_interpbench_structural_api() -> OfficialInterpBenchStructuralApi:
    """Load InterpBench's circuit evaluation functions."""
    try:
        from acdc.TLACDCCorrespondence import TLACDCCorrespondence
        from auto_circuit.utils.graph_utils import patchable_model
        from circuits_benchmark.utils.auto_circuit_utils import build_circuit
        from circuits_benchmark.utils.circuit.circuit import Circuit
        from circuits_benchmark.utils.circuit.circuit_eval import (
            build_from_acdc_correspondence,
            calculate_fpr_and_tpr,
            evaluate_hypothesis_circuit,
        )
        from circuits_benchmark.utils.circuit.circuit_node import CircuitNode
        from circuits_benchmark.utils.circuit.prepare_circuit import (
            prepare_circuit_for_evaluation,
        )
        from circuits_benchmark.utils.get_cases import get_cases
        from circuits_benchmark.utils.iit._acdc_utils import get_gt_circuit
    except ImportError as error:
        raise RuntimeError(
            "Cannot import InterpBench's circuit evaluation code. "
            "Initialize the InterpBench submodule and its submodules first."
        ) from error

    api = OfficialInterpBenchStructuralApi(
        get_cases=get_cases,
        patchable_model=patchable_model,
        tl_acdc_correspondence_class=TLACDCCorrespondence,
        circuit_class=Circuit,
        circuit_node_class=CircuitNode,
        build_circuit=build_circuit,
        build_from_acdc_correspondence=build_from_acdc_correspondence,
        calculate_fpr_and_tpr=calculate_fpr_and_tpr,
        evaluate_hypothesis_circuit=evaluate_hypothesis_circuit,
        prepare_circuit_for_evaluation=prepare_circuit_for_evaluation,
        get_gt_circuit=get_gt_circuit,
    )
    return api


def load_official_interpbench_api(
    method_id: str | None = None,
) -> OfficialInterpBenchApi:
    """Load the InterpBench runner for ``method_id`` and the circuit evaluation functions.

    If ``method_id`` is None, the function loads every runner.
    """
    structural = load_official_interpbench_structural_api()
    eap_config_class = None
    eap_runner_class = None
    acdc_config_class = None
    acdc_runner_class = None
    sp_config_class = None
    sp_runner_class = None
    try:
        if method_id is None or method_id in {"eap", "eap_ig"}:
            from circuits_benchmark.commands.algorithms.eap import EAPConfig, EAPRunner

            eap_config_class = EAPConfig
            eap_runner_class = EAPRunner
        if method_id is None or method_id == "acdc":
            from circuits_benchmark.commands.algorithms.acdc import ACDCRunner
            from circuits_benchmark.commands.algorithms.legacy_acdc import ACDCConfig

            acdc_config_class = ACDCConfig
            acdc_runner_class = ACDCRunner
        if method_id is None or method_id.startswith("subnetwork_probing_"):
            from circuits_benchmark.commands.algorithms.sp import SPConfig, SPRunner

            sp_config_class = SPConfig
            sp_runner_class = SPRunner
    except ImportError as error:
        raise RuntimeError(
            "Cannot import the InterpBench baseline runners. "
            "Initialize the InterpBench submodule and its submodules first."
        ) from error

    api = OfficialInterpBenchApi(
        eap_config_class=eap_config_class,
        eap_runner_class=eap_runner_class,
        acdc_config_class=acdc_config_class,
        acdc_runner_class=acdc_runner_class,
        sp_config_class=sp_config_class,
        sp_runner_class=sp_runner_class,
        **{field.name: getattr(structural, field.name) for field in fields(structural)},
    )
    return api
