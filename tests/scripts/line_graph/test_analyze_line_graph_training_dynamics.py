from __future__ import annotations

import json
import sys

from scripts.line_graph.analyze_line_graph_training_dynamics import main


def test_main_writes_hpo_dynamics_outputs(tmp_path, monkeypatch, capsys):
    metrics_path = tmp_path / "line_graph_dagformer_feature_attention_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "backend": "dagformer",
                "best_step": 100,
                "best_metric": 0.2,
                "final_metrics": {"cmd_minus_cpr": 0.25},
                "train_history": [{"step": 100, "metrics": {"train/bce": 0.8}}],
                "validation_history": [
                    {"step": 50, "metrics": {"cmd_minus_cpr": 0.3}},
                    {"step": 100, "metrics": {"cmd_minus_cpr": 0.2}},
                ],
            }
        )
        + "\n"
    )
    hpo_summary = tmp_path / "summary.json"
    hpo_summary.write_text(
        json.dumps(
            {
                "search_profile": "coarse",
                "expected_n_seeds": 1,
                "summaries": {
                    "dagformer": {
                        "selection_metric": "cmd_minus_cpr",
                        "results": [
                            {
                                "config_idx": 0,
                                "n_seeds": 1,
                                "expected_n_seeds": 1,
                                "is_complete": True,
                                "mean_best_metric": 0.2,
                                "config": {
                                    "alignment_input_dim": 16,
                                    "cases_per_step": 1,
                                    "dropout": 0.1,
                                    "feature_alignment": "feature_attention",
                                    "hidden_dim": 64,
                                    "learning_rate": 0.001,
                                    "num_heads": 4,
                                    "num_layers": 2,
                                    "weight_decay": 0.0,
                                },
                                "runs": [
                                    {
                                        "seed": 0,
                                        "metrics_path": str(metrics_path),
                                        "checkpoint_path": "/tmp/model.pt",
                                        "best_metric": 0.2,
                                        "best_step": 100,
                                    }
                                ],
                            }
                        ],
                    }
                },
            }
        )
        + "\n"
    )
    output_json = tmp_path / "dynamics.json"
    output_md = tmp_path / "dynamics.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_line_graph_training_dynamics.py",
            "--hpo-summary",
            str(hpo_summary),
            "--output-json",
            str(output_json),
            "--output-md",
            str(output_md),
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["backends"]["dagformer"]["top_configs"][0]["config_idx"] == 0
    assert json.loads(output_json.read_text())["backends"]["dagformer"]["n_configs"] == 1
    assert "# Line-Graph Training Dynamics" in output_md.read_text()
