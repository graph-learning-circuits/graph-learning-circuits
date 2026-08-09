"""A broken import in an entrypoint otherwise surfaces as a failed cluster job, minutes
into a queue wait rather than at the point of the change.
"""
import importlib
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

# Line-graph and InterpBench-family entrypoints.
MAINTAINED_LINE_GRAPH_SCRIPTS = [
    "scripts.line_graph.utils",
    "scripts.line_graph.resources",
    "scripts.line_graph.feature_source",
    "scripts.line_graph.orchestration",
    "scripts.line_graph.interpbench_case_selection",
    "scripts.line_graph.orchestrate_interpbench_feature_bank",
    "scripts.line_graph.line_graph_hpo_utils",
    "scripts.line_graph.line_graph_grid_search",
    "scripts.line_graph.orchestrate_line_graph_hpo",
    "scripts.line_graph.log_post_hpo_contract",
    "scripts.line_graph.launch_log_post_hpo",
    "scripts.line_graph.log_post_hpo_array_worker",
    "scripts.line_graph.evaluate_log_interpbench_checkpoint",
    "scripts.line_graph.aggregate_log_post_hpo",
    "scripts.line_graph.run_log_workflow",
    "scripts.line_graph.train_inductive_line_graph",
    "scripts.line_graph.compare_inductive_line_graph",
    "scripts.line_graph.compare_interpbench_runtime",
    "scripts.line_graph.analyze_line_graph_training_dynamics",
    "scripts.line_graph.evaluate_interpbench_baseline_runtime",
    "scripts.line_graph.line_graph_eval_utils",
    "scripts.line_graph.precompute_interpbench_feature_bank",
    "scripts.line_graph.preflight_additional_tracrbench",
    "scripts.line_graph.stage_additional_tracrbench_artifacts",
    "scripts.line_graph.summarize_additional_tracrbench_validation",
    "scripts.line_graph.validate_additional_tracrbench_reconstruction",
    "scripts.line_graph.preflight_line_graph_feature_bank",
]

# MIB line-graph helpers sit downstream and are not on the default InterpBench path.
MIB_LINE_GRAPH_SCRIPTS = [
    "scripts.line_graph.evaluate_mib_line_graph_task",
    "scripts.line_graph.precompute_mib_feature_bank",
]

# Shared utilities
SHARED_SCRIPTS = [
    "scripts.summarize_profile_events",
]

@pytest.mark.parametrize("module_name", MAINTAINED_LINE_GRAPH_SCRIPTS)
def test_maintained_line_graph_script_imports(module_name: str):
    module = importlib.import_module(module_name)
    assert module is not None


@pytest.mark.parametrize("module_name", MIB_LINE_GRAPH_SCRIPTS)
def test_mib_line_graph_script_imports(module_name: str):
    module = importlib.import_module(module_name)
    assert module is not None


@pytest.mark.parametrize("module_name", SHARED_SCRIPTS)
def test_shared_script_imports(module_name: str):
    module = importlib.import_module(module_name)
    assert module is not None


def test_maintained_line_graph_imports_do_not_load_mib_adapter():
    """A stray MIB import in an InterpBench entrypoint is invisible in an environment
    that has MIB installed, which is every environment the suite normally runs in.
    The subprocess blocks those modules outright so the boundary fails here instead.
    """
    repo_root = Path(__file__).resolve().parents[2]
    module_list = repr(MAINTAINED_LINE_GRAPH_SCRIPTS)
    script = textwrap.dedent(
        f"""
        import importlib
        import importlib.abc
        import sys
        from pathlib import Path

        repo_root = Path({str(repo_root)!r})
        for path in (repo_root, repo_root / "src"):
            path_text = str(path)
            if path_text not in sys.path:
                sys.path.insert(0, path_text)
        for path in (
            repo_root / "submodules" / "auto-circuit",
            repo_root / "submodules" / "tracr",
            repo_root / "submodules" / "mib-circuit-track",
            repo_root / "submodules" / "mib-circuit-track" / "EAP-IG" / "src",
        ):
            path_text = str(path)
            if path_text not in sys.path:
                sys.path.append(path_text)

        import mi.compat  # noqa: F401

        blocked = {{"mi.data.mib_case_adapter", "MIB_circuit_track"}}

        class BlockMibAdapter(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname in blocked or fullname.startswith("MIB_circuit_track."):
                    raise ImportError(f"blocked MIB dependency: {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockMibAdapter())
        for module_name in {module_list}:
            importlib.import_module(module_name)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_official_interpbench_baseline_entrypoint_has_one_canonical_adapter():
    """Baselines must reach the official implementations, not a local reimplementation.
    A leftover local scorer here would be reported as an official baseline number.
    """
    repo_root = Path(__file__).resolve().parents[2]
    source = (
        repo_root / "scripts" / "line_graph" / "evaluate_interpbench_baseline_runtime.py"
    ).read_text(encoding="utf-8")

    assert "mi.evaluation.official_interpbench_baselines import" in source
    assert "run_official_interpbench_baseline" in source
    for retired_reference in (
        "mi.evaluation.gradient_baselines",
        "acdc_prune_scores",
        "compute_eap_scores",
        "compute_subnetwork_probing_scores",
        "interpbench_to_patchable",
        "compute_edge_metrics",
        "prune_scores_to_edge_tensor",
    ):
        assert retired_reference not in source
