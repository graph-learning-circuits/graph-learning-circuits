"""Check that the experiment scripts import without errors."""

import importlib
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

MAINTAINED_INTERPBENCH_SCRIPTS = [
    "mi.data.feature_source",
    "scripts.graph_learning_hpo",
    "scripts.hpo_candidate_worker",
    "scripts.post_hpo_plan",
    "scripts.post_hpo_worker",
    "scripts.aggregate_post_hpo",
    "scripts.evaluate_interpbench_checkpoint",
    "scripts.evaluate_interpbench_secondary_metrics",
    "scripts.train_graph_learner",
    "scripts.run_pg_explainer",
    "scripts.run_baselines",
    "scripts.precompute_interpbench_feature_bank",
    "scripts.preflight_feature_bank",
    "scripts.inspect_structural_split",
]

MAINTAINED_DATA_SCRIPTS = [
    "scripts.preflight_additional_tracrbench",
    "scripts.stage_additional_tracrbench",
]


@pytest.mark.parametrize("module_name", MAINTAINED_INTERPBENCH_SCRIPTS)
def test_maintained_interpbench_script_imports(module_name: str):
    module = importlib.import_module(module_name)
    assert module is not None


@pytest.mark.parametrize("module_name", MAINTAINED_DATA_SCRIPTS)
def test_maintained_data_script_imports(module_name: str):
    module = importlib.import_module(module_name)
    assert module is not None


def test_maintained_interpbench_imports_do_not_load_mib_adapter():
    """Block MIB imports to check that InterpBench entrypoints do not require them."""
    repo_root = Path(__file__).resolve().parents[2]
    module_list = repr(MAINTAINED_INTERPBENCH_SCRIPTS)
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
            repo_root / "submodules" / "mib",
            repo_root / "submodules" / "mib" / "EAP-IG" / "src",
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
