import importlib.util

import mi.evaluation as evaluation
import mi.importance.training as training


def test_all_declared_package_exports_are_importable():
    namespace: dict[str, object] = {}
    exec("from mi.evaluation import *", namespace)

    assert set(evaluation.__all__).issubset(namespace)
    for name in evaluation.__all__:
        assert getattr(evaluation, name) is namespace[name]


def test_package_exports_maintained_shared_evaluation_surface():
    assert evaluation.run_eap_method is not None
    assert evaluation.OfficialInterpBenchBaselineConfig is not None
    assert evaluation.OfficialInterpBenchBaselineResult is not None
    assert evaluation.run_official_interpbench_baseline is not None
    assert evaluation.OfficialInterpBenchEvaluationConfig is not None
    assert evaluation.OfficialInterpBenchScoreVector is not None
    assert evaluation.OFFICIAL_INTERPBENCH_EVALUATION_SPEC_SHA256 is not None
    assert evaluation.evaluate_official_interpbench_scores is not None
    assert evaluation.load_official_interpbench_evaluation_artifact is not None
    assert evaluation.evaluate_cmd_cpr is not None


def test_package_preserves_lazy_submodule_attributes():
    assert (
        evaluation.official_interpbench_evaluation.evaluate_official_interpbench_scores
        is evaluation.evaluate_official_interpbench_scores
    )
    assert (
        evaluation.runtime_timing.runtime_timing_total
        is evaluation.runtime_timing_total
    )


def test_package_does_not_export_frozen_experiment_runners():
    assert not hasattr(evaluation, "BenchmarkSuite")
    assert not hasattr(evaluation, "ExperimentRunner")
    assert not hasattr(evaluation, "run_quick_experiment")
    assert not hasattr(evaluation, "evaluate_dual_from_edge_scores")


def test_package_does_not_export_retired_local_interpbench_baselines():
    for name in (
        "GradientBaselineResult",
        "generate_interpbench_data",
        "create_mib_dataloader",
        "create_interpbench_dataloader",
        "compute_eap_scores",
        "compute_subnetwork_probing_scores",
        "prune_scores_to_edge_tensor",
        "evaluate_eap_on_interpbench",
        "evaluate_subnetwork_probing_on_interpbench",
        "MetricResult",
        "compute_edge_metrics",
        "compute_metrics",
        "compute_node_metrics",
        "find_optimal_threshold",
        "auroc",
        "interpbench_to_patchable",
        "evaluate_eap_scores",
        "load_interpbench_validation_context",
        "AUROCEvaluator",
        "AutocircuitLineGraphValidationContext",
    ):
        assert name not in evaluation.__all__
        assert name not in dir(evaluation)
    assert "gradient_baselines" not in evaluation._DEFERRED_SUBMODULES
    assert "metrics" not in evaluation._DEFERRED_SUBMODULES
    assert "interpbench_eval" not in evaluation._DEFERRED_SUBMODULES
    assert "line_graph_validation" not in evaluation._DEFERRED_SUBMODULES
    assert importlib.util.find_spec("mi.evaluation.metrics") is None


def test_training_package_does_not_export_reporting_facing_interpbench_paths():
    for name in (
        "build_interpbench_validation_contexts",
        "build_interpbench_validation_fns",
        "evaluate_line_graph_case_store",
        "evaluate_line_graph_setup",
        "summarize_line_graph_evaluation",
        "write_line_graph_evaluation",
        "write_comparison_summary",
    ):
        assert name not in training.__all__
        assert name not in dir(training)


def test_package_does_not_export_retired_circuit_converter_surface():
    assert not hasattr(evaluation, "circuit_converters")
    assert not hasattr(evaluation, "prune_scores_to_interpbench_circuit")
    assert not hasattr(evaluation, "prune_scores_to_interpbench_circuit_topk")
    assert not hasattr(evaluation, "prune_scores_to_mib_graph")
    assert not hasattr(evaluation, "prune_scores_to_mib_graph_topk")
    assert importlib.util.find_spec("mi.evaluation.circuit_converters") is None


def test_package_does_not_export_subnetwork_probing_under_edge_pruning_names():
    assert not hasattr(evaluation, "compute_edge_pruning_scores")
    assert not hasattr(evaluation, "evaluate_edge_pruning_on_interpbench")
