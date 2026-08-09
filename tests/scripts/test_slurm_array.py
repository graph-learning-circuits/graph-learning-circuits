from __future__ import annotations

import json

from scripts.slurm_array import submit_slurm_array, submit_task_buckets


def test_submit_slurm_array_dry_run_writes_mapping_and_script(tmp_path):
    job_id, n_tasks = submit_slurm_array(
        output_dir=str(tmp_path),
        tasks=[("dagformer", 0, 0), ("dagformer", 1, 0)],
        field_names=["backend", "config_idx", "seed"],
        phase="line_graph_hpo",
        extra_cli_args=["--feature-bank-root", "/tmp/fb", "--wandb-group", "line graph hpo"],
        dry_run=True,
        partition="standard",
        qos="normal",
        mem="64G",
        cpus="8",
        script_module="scripts.line_graph.line_graph_grid_search",
    )

    assert job_id is None
    assert n_tasks == 2
    mapping_files = list(tmp_path.glob("line_graph_hpo_*_task_mapping.json"))
    assert len(mapping_files) == 1
    payload = json.loads(mapping_files[0].read_text())
    assert payload["tasks"]["0"]["backend"] == "dagformer"
    sbatch = (tmp_path / "sbatch_scripts" / "line_graph_hpo.sbatch").read_text()
    assert "#SBATCH -p standard" in sbatch
    assert "#SBATCH --qos=normal" in sbatch
    assert "#SBATCH --gres=gpu:1" in sbatch
    assert "#SBATCH --time=" not in sbatch
    assert "python -m scripts.line_graph.line_graph_grid_search" in sbatch
    assert "--feature-bank-root /tmp/fb" in sbatch
    assert "--wandb-group 'line graph hpo'" in sbatch
    assert "ARRAY_TASK_INDEX=$SLURM_ARRAY_TASK_ID" in sbatch
    assert "task = mapping['tasks']['$ARRAY_TASK_INDEX']" in sbatch
    assert "print(task['backend'])" in sbatch
    assert "print(task['config_idx'])" in sbatch
    assert "print(task['seed'])" in sbatch


def test_submit_slurm_array_rejects_both_extra_cli_inputs(tmp_path):
    try:
        submit_slurm_array(
            output_dir=str(tmp_path),
            tasks=[("dagformer", 0, 0)],
            field_names=["backend", "config_idx", "seed"],
            phase="line_graph_hpo",
            extra_cli_flags="--feature-bank-root /tmp/fb",
            extra_cli_args=["--feature-bank-root", "/tmp/fb"],
            dry_run=True,
            script_module="scripts.line_graph.line_graph_grid_search",
        )
    except ValueError as exc:
        assert "at most one" in str(exc)
    else:
        raise AssertionError("Expected conflicting extra_cli inputs to raise.")


def test_submit_slurm_array_supports_afterany_dependencies(tmp_path):
    submit_slurm_array(
        output_dir=str(tmp_path),
        tasks=[("dagformer", 0, 0)],
        field_names=["backend", "config_idx", "seed"],
        phase="line_graph_hpo_fold_aggregate",
        dry_run=True,
        dependency_job_ids="12345",
        dependency_type="afterany",
        script_module="scripts.line_graph.line_graph_grid_search",
    )

    sbatch = (
        tmp_path / "sbatch_scripts" / "line_graph_hpo_fold_aggregate.sbatch"
    ).read_text()
    assert "#SBATCH --dependency=afterany:12345" in sbatch


def test_submit_task_buckets_uses_custom_gres_resolver(tmp_path):
    results = submit_task_buckets(
        output_dir=str(tmp_path),
        tasks=[("a", 1), ("b", 2)],
        field_names=["name", "gpu_count"],
        phase="bucketed",
        gpu_count_resolver=lambda task: int(task[1]),
        dry_run=True,
        script_module="demo.module",
        gres_resolver=lambda gpu_count: f"accel:{gpu_count}",
    )

    assert results == [(None, 1), (None, 1)]
    first = (tmp_path / "sbatch_scripts" / "bucketed_g1.sbatch").read_text()
    second = (tmp_path / "sbatch_scripts" / "bucketed_g2.sbatch").read_text()
    assert "#SBATCH --gres=accel:1" in first
    assert "#SBATCH --gres=accel:2" in second
