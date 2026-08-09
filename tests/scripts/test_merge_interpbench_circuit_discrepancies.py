from __future__ import annotations

import json

from scripts.merge_interpbench_circuit_discrepancies import main


def test_merge_interpbench_circuit_discrepancies_combines_shards(
    monkeypatch,
    tmp_path,
):
    input_dir = tmp_path / "shards"
    input_dir.mkdir()
    shard_20 = {
        "analysis_contract": {
            "behavior_surface": "demo",
            "score_name": "retained_behavior",
        },
        "selected_case_ids": ["20"],
        "progress": {
            "n_selected_cases": 1,
            "n_completed_cases": 1,
            "completed_case_ids": ["20"],
        },
        "selected_case_index": [
            {
                "case_id": "20",
                "source": "original",
                "program_name": "map_demo",
                "task_description": "demo task",
                "reconstruction_status": "benchmark_native_reconstructed",
                "terminal_output_status": "terminal_output_only_in_reconstruction",
                "diagnostic_flags": ["node_inventory_differs"],
                "released_components": 1,
            }
        ],
        "summary": {"n_cases": 1},
        "results": [
            {
                "case_id": "20",
                "source": "original",
                "program_name": "map_demo",
                "reconstruction_status": "benchmark_native_reconstructed",
                "terminal_output_status": "terminal_output_only_in_reconstruction",
                "diagnostic_flags": ["node_inventory_differs"],
                "ablation_surface_status": "ablation_surface_differs",
                "released_ablatable_nodes": ["blocks.0.hook_mlp_out"],
                "reconstructed_ablatable_nodes": [
                    "blocks.0.attn.hook_result[0]",
                    "blocks.0.hook_mlp_out",
                ],
                "shared_ablatable_nodes": ["blocks.0.hook_mlp_out"],
                "released_only_ablatable_nodes": [],
                "reconstructed_only_ablatable_nodes": ["blocks.0.attn.hook_result[0]"],
                "model_ablatable_nodes": [
                    "blocks.0.attn.hook_result[0]",
                    "blocks.0.hook_mlp_out",
                ],
                "released_retained_behavior": 0.40,
                "reconstructed_retained_behavior": 0.72,
                "shared_retained_behavior": 0.40,
                "released_minus_shared": 0.0,
                "reconstructed_minus_shared": 0.32,
                "max_samples": 64,
                "batch_size": 8,
                "use_mean_cache": True,
                "relative_change": True,
                "released_only_node_effects": [],
                "reconstructed_only_node_effects": [
                    {
                        "node_label": "blocks.0.attn.hook_result[0]",
                        "added_to_shared_retained_behavior": 0.72,
                        "added_to_shared_delta": 0.32,
                        "removed_from_parent_retained_behavior": 0.40,
                        "removed_from_parent_delta": 0.32,
                    }
                ],
            }
        ],
    }
    shard_3 = {
        "analysis_contract": {
            "behavior_surface": "demo",
            "score_name": "retained_behavior",
        },
        "selected_case_ids": ["3"],
        "progress": {
            "n_selected_cases": 1,
            "n_completed_cases": 1,
            "completed_case_ids": ["3"],
        },
        "selected_case_index": [
            {
                "case_id": "3",
                "source": "original",
                "program_name": "frac_prevs",
                "task_description": "demo task",
                "reconstruction_status": "benchmark_native_reconstructed",
                "terminal_output_status": "released_includes_terminal_output",
                "diagnostic_flags": ["node_inventory_differs"],
                "released_components": 3,
            }
        ],
        "summary": {"n_cases": 1},
        "results": [
            {
                "case_id": "3",
                "source": "original",
                "program_name": "frac_prevs",
                "reconstruction_status": "benchmark_native_reconstructed",
                "terminal_output_status": "released_includes_terminal_output",
                "diagnostic_flags": ["node_inventory_differs"],
                "ablation_surface_status": "ablation_surface_differs",
                "released_ablatable_nodes": ["blocks.1.attn.hook_result[2]"],
                "reconstructed_ablatable_nodes": ["blocks.1.attn.hook_result[0]"],
                "shared_ablatable_nodes": [],
                "released_only_ablatable_nodes": ["blocks.1.attn.hook_result[2]"],
                "reconstructed_only_ablatable_nodes": ["blocks.1.attn.hook_result[0]"],
                "model_ablatable_nodes": [
                    "blocks.1.attn.hook_result[0]",
                    "blocks.1.attn.hook_result[2]",
                ],
                "released_retained_behavior": 1.0,
                "reconstructed_retained_behavior": 0.28,
                "shared_retained_behavior": 0.28,
                "released_minus_shared": 0.72,
                "reconstructed_minus_shared": 0.0,
                "max_samples": 64,
                "batch_size": 8,
                "use_mean_cache": True,
                "relative_change": True,
                "released_only_node_effects": [
                    {
                        "node_label": "blocks.1.attn.hook_result[2]",
                        "added_to_shared_retained_behavior": 1.0,
                        "added_to_shared_delta": 0.72,
                        "removed_from_parent_retained_behavior": 0.28,
                        "removed_from_parent_delta": 0.72,
                    }
                ],
                "reconstructed_only_node_effects": [
                    {
                        "node_label": "blocks.1.attn.hook_result[0]",
                        "added_to_shared_retained_behavior": 0.28,
                        "added_to_shared_delta": 0.0,
                        "removed_from_parent_retained_behavior": 0.28,
                        "removed_from_parent_delta": 0.0,
                    }
                ],
            }
        ],
    }
    (input_dir / "20.json").write_text(
        json.dumps(shard_20, indent=2) + "\n",
        encoding="utf-8",
    )
    (input_dir / "3.json").write_text(
        json.dumps(shard_3, indent=2) + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "merged.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "merge_interpbench_circuit_discrepancies.py",
            "--input-dir",
            str(input_dir),
            "--output-json",
            str(output_path),
        ],
    )

    main()

    merged = json.loads(output_path.read_text(encoding="utf-8"))
    assert merged["selected_case_ids"] == ["3", "20"]
    assert merged["progress"]["n_completed_cases"] == 2
    assert merged["summary"]["n_cases"] == 2
    assert merged["summary"]["n_released_outperforms_rebuilt"] == 1
    assert merged["summary"]["n_rebuilt_outperforms_released"] == 1
    assert merged["summary"]["n_scored_released_only_nodes"] == 1
    assert merged["summary"]["n_scored_reconstructed_only_nodes"] == 2
