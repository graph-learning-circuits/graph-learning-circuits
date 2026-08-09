"""Scoring circuits against the benchmarks' own evaluators.

Exports resolve lazily, so importing a small utility from here does not pull
in the benchmark adapters and their heavy dependencies.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_DEFERRED_EXPORTS = {
    "OfficialInterpBenchBaselineConfig": (
        "mi.evaluation.official_interpbench_baselines",
        "OfficialInterpBenchBaselineConfig",
    ),
    "OfficialInterpBenchBaselineResult": (
        "mi.evaluation.official_interpbench_baselines",
        "OfficialInterpBenchBaselineResult",
    ),
    "run_official_interpbench_baseline": (
        "mi.evaluation.official_interpbench_baselines",
        "run_official_interpbench_baseline",
    ),
    "OfficialInterpBenchEvaluationConfig": (
        "mi.evaluation.official_interpbench_evaluation",
        "OfficialInterpBenchEvaluationConfig",
    ),
    "OfficialInterpBenchScoreVector": (
        "mi.evaluation.official_interpbench_evaluation",
        "OfficialInterpBenchScoreVector",
    ),
    "OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256": (
        "mi.evaluation.official_interpbench_evaluation",
        "OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256",
    ),
    "evaluate_official_interpbench_scores": (
        "mi.evaluation.official_interpbench_evaluation",
        "evaluate_official_interpbench_scores",
    ),
    "load_official_interpbench_evaluation_artifact": (
        "mi.evaluation.official_interpbench_evaluation",
        "load_official_interpbench_evaluation_artifact",
    ),
    "run_eap_method": ("mi.evaluation.mib_methods", "run_eap_method"),
    "autocircuit_to_eap_node_name": (
        "mi.evaluation.mib_methods",
        "autocircuit_to_eap_node_name",
    ),
    "autocircuit_edge_to_mib_name": (
        "mi.evaluation.mib_methods",
        "autocircuit_edge_to_mib_name",
    ),
    "build_node_to_edge_mapping": (
        "mi.evaluation.mib_methods",
        "build_node_to_edge_mapping",
    ),
    "eap_scores_to_flat_edges": (
        "mi.evaluation.mib_methods",
        "eap_scores_to_flat_edges",
    ),
    "CMDCPRResult": ("mi.evaluation.cmd_cpr", "CMDCPRResult"),
    "get_task_metric": ("mi.evaluation.cmd_cpr", "get_task_metric"),
    "evaluate_cmd_cpr": ("mi.evaluation.cmd_cpr", "evaluate_cmd_cpr"),
    "evaluate_edge_scores_cmd_cpr": (
        "mi.evaluation.cmd_cpr",
        "evaluate_edge_scores_cmd_cpr",
    ),
    "compute_cmd_cpr_from_log_alpha": (
        "mi.evaluation.cmd_cpr",
        "compute_cmd_cpr_from_log_alpha",
    ),
    "batch_evaluate_cmd_cpr": ("mi.evaluation.cmd_cpr", "batch_evaluate_cmd_cpr"),
    "format_cmd_cpr_results": ("mi.evaluation.cmd_cpr", "format_cmd_cpr_results"),
    "DEFAULT_PERCENTAGES": ("mi.evaluation.cmd_cpr", "DEFAULT_PERCENTAGES"),
    "RUNTIME_TIMING_SCHEMA_VERSION": (
        "mi.evaluation.runtime_timing",
        "RUNTIME_TIMING_SCHEMA_VERSION",
    ),
    "RUNTIME_TIMING_SUMMARY_SCHEMA_VERSION": (
        "mi.evaluation.runtime_timing",
        "RUNTIME_TIMING_SUMMARY_SCHEMA_VERSION",
    ),
    "EXECUTION_PLAN_SCHEMA_VERSION": (
        "mi.evaluation.runtime_timing",
        "EXECUTION_PLAN_SCHEMA_VERSION",
    ),
    "ExecutionOption": (
        "mi.evaluation.runtime_timing",
        "ExecutionOption",
    ),
    "ExecutionObservation": (
        "mi.evaluation.runtime_timing",
        "ExecutionObservation",
    ),
    "ExecutionPlan": (
        "mi.evaluation.runtime_timing",
        "ExecutionPlan",
    ),
    "ExecutionPlanError": (
        "mi.evaluation.runtime_timing",
        "ExecutionPlanError",
    ),
    "RuntimeTimingRecorder": (
        "mi.evaluation.runtime_timing",
        "RuntimeTimingRecorder",
    ),
    "WorkloadSnapshot": (
        "mi.evaluation.runtime_timing",
        "WorkloadSnapshot",
    ),
    "empty_runtime_timing": ("mi.evaluation.runtime_timing", "empty_runtime_timing"),
    "execute_execution_options": (
        "mi.evaluation.runtime_timing",
        "execute_execution_options",
    ),
    "runtime_environment_metadata": (
        "mi.evaluation.runtime_timing",
        "runtime_environment_metadata",
    ),
    "runtime_timing_stage_total": (
        "mi.evaluation.runtime_timing",
        "runtime_timing_stage_total",
    ),
    "runtime_timing_stages": (
        "mi.evaluation.runtime_timing",
        "runtime_timing_stages",
    ),
    "runtime_timing_summary_delta": (
        "mi.evaluation.runtime_timing",
        "runtime_timing_summary_delta",
    ),
    "runtime_timing_total": ("mi.evaluation.runtime_timing", "runtime_timing_total"),
    "resolve_execution_plan": (
        "mi.evaluation.runtime_timing",
        "resolve_execution_plan",
    ),
    "summarize_runtime_timings": (
        "mi.evaluation.runtime_timing",
        "summarize_runtime_timings",
    ),
}


_DEFERRED_SUBMODULES = {
    "official_interpbench_baselines": (
        "mi.evaluation.official_interpbench_baselines"
    ),
    "official_interpbench_evaluation": (
        "mi.evaluation.official_interpbench_evaluation"
    ),
    "mib_methods": "mi.evaluation.mib_methods",
    "cmd_cpr": "mi.evaluation.cmd_cpr",
    "runtime_timing": "mi.evaluation.runtime_timing",
}


def __getattr__(name: str) -> Any:
    if name in _DEFERRED_EXPORTS:
        module_name, attr_name = _DEFERRED_EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    if name not in _DEFERRED_SUBMODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = import_module(_DEFERRED_SUBMODULES[name])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_DEFERRED_SUBMODULES))


__all__ = list(_DEFERRED_EXPORTS)
