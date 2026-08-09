from __future__ import annotations

import json

import pytest

from mi.importance.training.dynamics_analysis import (
    _summarize_grouped_cv_trial,
    summarize_hpo_dynamics,
    summarize_training_run,
)


def test_summarize_training_run_tracks_directional_dynamics():
    payload = {
        "backend": "dagformer",
        "best_step": 100,
        "best_metric": 0.3,
        "final_metrics": {"cmd_minus_cpr": 0.35},
        "train_history": [
            {
                "step": 1,
                "metrics": {
                    "train/bce": 1.2,
                    "train/grad_norm": 2.0,
                    "train/step_s": 0.8,
                    "system/host/max_rss_gib": 5.0,
                    "system/cuda:0/alloc_gib": 0.5,
                },
            },
            {
                "step": 100,
                "metrics": {
                    "train/bce": 0.9,
                    "train/grad_norm": 1.5,
                    "train/step_s": 0.7,
                    "system/host/max_rss_gib": 6.0,
                    "system/cuda:0/alloc_gib": 0.7,
                },
            },
            {
                "step": 150,
                "metrics": {
                    "train/bce": 0.8,
                    "train/grad_norm": 1.0,
                    "train/step_s": 0.6,
                    "system/host/max_rss_gib": 5.5,
                    "system/cuda:0/alloc_gib": 0.6,
                },
            },
        ],
        "validation_history": [
            {
                "step": 50,
                "metrics": {
                    "cmd_minus_cpr": 0.4,
                    "val_bce": 1.1,
                    "val_bce_weighted": 1.25,
                    "val_runtime_s": 10.0,
                    "val_callback_build_s": 5.0,
                    "val_selection_metric_std": 0.06,
                    "system/host/max_rss_gib": 7.0,
                    "system/cuda:0/alloc_gib": 0.8,
                },
            },
            {
                "step": 100,
                "metrics": {
                    "cmd_minus_cpr": 0.3,
                    "val_bce": 0.95,
                    "val_bce_weighted": 0.95,
                    "val_runtime_s": 4.0,
                    "val_callback_build_s": 0.0,
                    "val_selection_metric_std": 0.02,
                    "system/host/max_rss_gib": 6.5,
                    "system/cuda:0/alloc_gib": 0.9,
                },
            },
            {
                "step": 150,
                "metrics": {
                    "cmd_minus_cpr": 0.35,
                    "val_bce": 0.85,
                    "val_bce_weighted": 0.9,
                    "val_runtime_s": 4.5,
                    "val_callback_build_s": 0.0,
                    "val_selection_metric_std": 0.03,
                    "system/host/max_rss_gib": 6.8,
                    "system/cuda:0/alloc_gib": 0.85,
                },
            },
        ],
    }

    summary = summarize_training_run(payload, selection_metric="cmd_minus_cpr", tail_points=3)

    assert summary["selection_metric_direction"] == "min"
    assert summary["best_step_fraction"] == pytest.approx(100 / 150)
    assert summary["improvement_from_initial"] == pytest.approx(0.1)
    assert summary["regret_to_best"] == pytest.approx(0.05)
    assert summary["tail_directional_slope"] == pytest.approx(0.0005)
    assert summary["late_best"] is False
    assert summary["max_train_bce"] == pytest.approx(1.2)
    assert summary["max_train_grad_norm"] == pytest.approx(2.0)
    assert summary["has_extreme_train_spike"] is False
    assert summary["train_val_weighted_bce_gap_at_best"] == pytest.approx(0.05)
    assert summary["train_val_weighted_bce_gap_final"] == pytest.approx(0.1)
    assert summary["validation_worse_move_rate"] == pytest.approx(0.5)
    assert summary["mean_validation_timings"]["val_runtime_s"] == pytest.approx(6.1666666667)
    assert summary["max_validation_runtime_s"] == pytest.approx(10.0)
    assert summary["max_validation_callback_build_s"] == pytest.approx(5.0)
    assert summary["mean_validation_selection_std"] == pytest.approx(0.0366666667)
    assert summary["peak_host_metrics"]["system/host/max_rss_gib"] == pytest.approx(6.0)
    assert summary["peak_cuda_metrics"]["system/cuda:0/alloc_gib"] == pytest.approx(0.7)
    assert summary["peak_validation_host_metrics"]["system/host/max_rss_gib"] == pytest.approx(7.0)
    assert summary["peak_validation_cuda_metrics"]["system/cuda:0/alloc_gib"] == pytest.approx(0.9)


def test_summarize_training_run_resolves_auroc_from_validation_aliases():
    payload = {
        "backend": "dagformer",
        "best_step": 20,
        "best_metric": 0.9,
        "final_metrics": {"val_auroc": 0.8},
        "train_history": [
            {"step": 10, "metrics": {"train/bce": 0.7, "train/grad_norm": 1.5}},
            {"step": 20, "metrics": {"train/bce": 0.6, "train/grad_norm": 1.0}},
        ],
        "validation_history": [
            {
                "step": 10,
                "metrics": {"val_auroc": 0.7, "val_bce": 0.9, "val_bce_weighted": 1.0},
            },
            {
                "step": 20,
                "metrics": {"val_auroc": 0.9, "val_bce": 0.8, "val_bce_weighted": 0.9},
            },
        ],
    }

    summary = summarize_training_run(payload, selection_metric="auroc", tail_points=2)

    assert summary["selection_metric_direction"] == "max"
    assert summary["best_metric"] == pytest.approx(0.9)
    assert summary["final_metric"] == pytest.approx(0.8)
    assert summary["best_validation_metric"] == pytest.approx(0.9)


def test_summarize_hpo_dynamics_reports_dominated_values(tmp_path):
    def write_metrics(path, *, best_metric, final_metric, best_step):
        path.write_text(
            json.dumps(
                {
                    "backend": "dagformer",
                    "best_step": best_step,
                    "best_metric": best_metric,
                    "final_metrics": {"cmd_minus_cpr": final_metric},
                    "train_history": [
                        {
                            "step": 100,
                            "metrics": {
                                "train/bce": 0.6,
                                "train/grad_norm": 2.0,
                            },
                        },
                        {
                            "step": 200,
                            "metrics": {
                                "train/bce": 0.5,
                                "train/grad_norm": 1.0,
                            },
                        },
                    ],
                    "validation_history": [
                        {
                            "step": 100,
                            "metrics": {
                                "cmd_minus_cpr": final_metric,
                                "val_bce": 0.7,
                                "val_bce_weighted": 0.75,
                            },
                        },
                        {
                            "step": best_step,
                            "metrics": {
                                "cmd_minus_cpr": best_metric,
                                "val_bce": 0.6,
                                "val_bce_weighted": 0.65,
                            },
                        },
                    ],
                }
            )
            + "\n"
        )

    metrics_paths = []
    configs = [
        (0, {"learning_rate": 3e-4, "hidden_dim": 64, "num_layers": 2, "top_k": 4}, 0.20),
        (1, {"learning_rate": 3e-4, "hidden_dim": 64, "num_layers": 2, "top_k": 8}, 0.30),
        (2, {"learning_rate": 1e-3, "hidden_dim": 64, "num_layers": 2, "top_k": 4}, 0.25),
        (3, {"learning_rate": 1e-3, "hidden_dim": 64, "num_layers": 2, "top_k": 8}, 0.35),
    ]
    rows = []
    for config_idx, config, best_metric in configs:
        metrics_path = tmp_path / f"config_{config_idx:03d}.json"
        write_metrics(
            metrics_path,
            best_metric=best_metric,
            final_metric=best_metric + 0.01,
            best_step=100,
        )
        metrics_paths.append(metrics_path)
        rows.append(
            {
                "config_idx": config_idx,
                "n_seeds": 1,
                "expected_n_seeds": 1,
                "is_complete": True,
                "mean_best_metric": best_metric,
                "config": config,
                "runs": [
                    {
                        "seed": 0,
                        "metrics_path": str(metrics_path),
                        "checkpoint_path": f"/tmp/config_{config_idx:03d}.pt",
                        "best_metric": best_metric,
                        "best_step": 100,
                    }
                ],
            }
        )
    payload = {
        "search_profile": "coarse",
        "expected_n_seeds": 1,
        "summaries": {
            "dagformer": {
                "selection_metric": "cmd_minus_cpr",
                "results": rows,
            }
        },
    }

    summary = summarize_hpo_dynamics(payload, min_dominance_groups=2)
    backend = summary["backends"]["dagformer"]

    assert backend["top_configs"][0]["config_idx"] == 0
    assert backend["dynamics_overview"]["unstable_seed_rate"] == pytest.approx(0.0)
    assert backend["dynamics_overview"]["mean_std_best_metric"] == pytest.approx(0.0)
    dominated = backend["matched_comparisons"]["top_k"]["dominated_values"]
    assert dominated == [
        {
            "value": 8,
            "dominated_by": 4,
            "matched_groups": 2,
            "wins_for_dominator": 2,
            "ties": 0,
        }
    ]


def test_summarize_hpo_dynamics_prefers_complete_rows_for_evidence(tmp_path):
    def write_metrics(path, *, best_metric, final_metric, best_step):
        path.write_text(
            json.dumps(
                {
                    "backend": "dagformer",
                    "best_step": best_step,
                    "best_metric": best_metric,
                    "final_metrics": {"cmd_minus_cpr": final_metric},
                    "train_history": [
                        {
                            "step": 50,
                            "metrics": {
                                "train/bce": 0.6,
                                "train/grad_norm": 2.0,
                            },
                        },
                        {
                            "step": 100,
                            "metrics": {
                                "train/bce": 0.5,
                                "train/grad_norm": 1.0,
                            },
                        },
                    ],
                    "validation_history": [
                        {
                            "step": 50,
                            "metrics": {
                                "cmd_minus_cpr": best_metric + 0.02,
                                "val_bce": 0.7,
                                "val_bce_weighted": 0.75,
                            },
                        },
                        {
                            "step": best_step,
                            "metrics": {
                                "cmd_minus_cpr": best_metric,
                                "val_bce": 0.6,
                                "val_bce_weighted": 0.65,
                            },
                        },
                        {
                            "step": 100,
                            "metrics": {
                                "cmd_minus_cpr": final_metric,
                                "val_bce": 0.62,
                                "val_bce_weighted": 0.67,
                            },
                        },
                    ],
                }
            )
            + "\n"
        )

    def build_row(
        config_idx: int,
        config: dict[str, object],
        *,
        best_metric: float,
        n_seeds: int,
        expected_n_seeds: int,
    ) -> dict[str, object]:
        runs = []
        for seed in range(n_seeds):
            metrics_path = tmp_path / f"config_{config_idx:03d}_seed{seed}.json"
            write_metrics(
                metrics_path,
                best_metric=best_metric,
                final_metric=best_metric + 0.01,
                best_step=100,
            )
            runs.append(
                {
                    "seed": seed,
                    "metrics_path": str(metrics_path),
                    "checkpoint_path": f"/tmp/config_{config_idx:03d}_seed{seed}.pt",
                    "best_metric": best_metric,
                    "best_step": 100,
                }
            )
        return {
            "config_idx": config_idx,
            "n_seeds": n_seeds,
            "expected_n_seeds": expected_n_seeds,
            "is_complete": n_seeds == expected_n_seeds,
            "mean_best_metric": best_metric,
            "std_best_metric": 0.0,
            "min_best_metric": best_metric,
            "max_best_metric": best_metric,
            "mean_best_step": 100.0,
            "std_best_step": 0.0,
            "config": config,
            "runs": runs,
        }

    payload = {
        "search_profile": "coarse",
        "expected_n_seeds": 2,
        "summaries": {
            "dagformer": {
                "selection_metric": "cmd_minus_cpr",
                "results": [
                    build_row(
                        0,
                        {
                            "learning_rate": 3e-4,
                            "hidden_dim": 64,
                            "num_layers": 2,
                            "top_k": 4,
                        },
                        best_metric=0.20,
                        n_seeds=2,
                        expected_n_seeds=2,
                    ),
                    build_row(
                        1,
                        {
                            "learning_rate": 3e-4,
                            "hidden_dim": 64,
                            "num_layers": 2,
                            "top_k": 8,
                        },
                        best_metric=0.30,
                        n_seeds=2,
                        expected_n_seeds=2,
                    ),
                    build_row(
                        2,
                        {
                            "learning_rate": 1e-3,
                            "hidden_dim": 64,
                            "num_layers": 2,
                            "top_k": 4,
                        },
                        best_metric=0.25,
                        n_seeds=2,
                        expected_n_seeds=2,
                    ),
                    build_row(
                        3,
                        {
                            "learning_rate": 1e-3,
                            "hidden_dim": 64,
                            "num_layers": 2,
                            "top_k": 8,
                        },
                        best_metric=0.35,
                        n_seeds=2,
                        expected_n_seeds=2,
                    ),
                    build_row(
                        4,
                        {
                            "learning_rate": 1e-4,
                            "hidden_dim": 128,
                            "num_layers": 2,
                            "top_k": 8,
                        },
                        best_metric=0.05,
                        n_seeds=1,
                        expected_n_seeds=2,
                    ),
                ],
            }
        },
    }

    summary = summarize_hpo_dynamics(payload, min_dominance_groups=2)
    backend = summary["backends"]["dagformer"]

    assert backend["evidence_scope"] == "complete_only"
    assert backend["n_complete_configs"] == 4
    assert backend["n_partial_configs"] == 1
    assert backend["n_evidence_configs"] == 4
    assert backend["n_dynamics_available"] == 5
    assert backend["n_evidence_dynamics_available"] == 4
    assert [row["config_idx"] for row in backend["top_configs"][:2]] == [0, 2]
    assert backend["hyperparameter_groups"]["top_k"]["8"]["n_configs"] == 2
    assert backend["hyperparameter_groups"]["top_k"]["8"]["mean_best_metric"] == pytest.approx(
        0.325
    )
    assert backend["matched_comparisons"]["top_k"]["dominated_values"] == [
        {
            "value": 8,
            "dominated_by": 4,
            "matched_groups": 2,
            "wins_for_dominator": 2,
            "ties": 0,
        }
    ]


def test_summarize_hpo_dynamics_aggregates_all_seed_runs(tmp_path):
    def write_metrics(path, *, best_metric, final_metric, best_step, train_bce, grad_norm):
        path.write_text(
            json.dumps(
                {
                    "backend": "dagformer",
                    "best_step": best_step,
                    "best_metric": best_metric,
                    "final_metrics": {"cmd_minus_cpr": final_metric},
                    "train_history": [
                        {
                            "step": 50,
                            "metrics": {
                                "train/bce": train_bce,
                                "train/grad_norm": grad_norm,
                            },
                        },
                        {
                            "step": 100,
                            "metrics": {
                                "train/bce": train_bce * 1.1,
                                "train/grad_norm": grad_norm * 1.1,
                            },
                        },
                    ],
                    "validation_history": [
                        {
                            "step": 50,
                            "metrics": {
                                "cmd_minus_cpr": best_metric + 0.02,
                                "val_bce": 0.8,
                                "val_runtime_s": 12.0,
                                "val_callback_build_s": 6.0,
                                "val_selection_metric_std": 0.05,
                            },
                        },
                        {
                            "step": best_step,
                            "metrics": {
                                "cmd_minus_cpr": best_metric,
                                "val_bce": 0.7,
                                "val_runtime_s": 4.0,
                                "val_callback_build_s": 0.0,
                                "val_selection_metric_std": 0.02,
                            },
                        },
                        {
                            "step": 100,
                            "metrics": {
                                "cmd_minus_cpr": final_metric,
                                "val_bce": 0.9,
                                "val_runtime_s": 4.5,
                                "val_callback_build_s": 0.0,
                                "val_selection_metric_std": 0.03,
                            },
                        },
                    ],
                }
            )
            + "\n"
        )

    seed0 = tmp_path / "config_020_seed0.json"
    seed1 = tmp_path / "config_020_seed1.json"
    write_metrics(
        seed0,
        best_metric=0.24,
        final_metric=0.27,
        best_step=50,
        train_bce=0.6,
        grad_norm=2.0,
    )
    write_metrics(
        seed1,
        best_metric=0.36,
        final_metric=0.42,
        best_step=100,
        train_bce=150.0,
        grad_norm=2e5,
    )
    payload = {
        "search_profile": "coarse",
        "expected_n_seeds": 2,
        "summaries": {
            "dagformer": {
                "selection_metric": "cmd_minus_cpr",
                "results": [
                    {
                        "config_idx": 20,
                        "n_seeds": 2,
                        "expected_n_seeds": 2,
                        "is_complete": True,
                        "mean_best_metric": 0.30,
                        "std_best_metric": 0.06,
                        "min_best_metric": 0.24,
                        "max_best_metric": 0.36,
                        "mean_best_step": 75.0,
                        "std_best_step": 25.0,
                        "config": {
                            "alignment_input_dim": 96,
                            "feature_attention_role_dim": 16,
                            "feature_alignment": "feature_attention",
                            "learning_rate": 3e-4,
                            "hidden_dim": 128,
                        },
                        "runs": [
                            {
                                "seed": 0,
                                "metrics_path": str(seed0),
                                "best_metric": 0.24,
                                "best_step": 50,
                            },
                            {
                                "seed": 1,
                                "metrics_path": str(seed1),
                                "best_metric": 0.36,
                                "best_step": 100,
                            },
                        ],
                    }
                ],
            }
        },
    }

    summary = summarize_hpo_dynamics(payload)
    backend = summary["backends"]["dagformer"]
    top = backend["top_configs"][0]

    assert top["dynamics"]["n_runs"] == 2
    assert top["dynamics"]["n_dynamics_available"] == 2
    assert top["dynamics"]["best_step"] == pytest.approx(75.0)
    assert top["dynamics"]["best_step_fraction"] == pytest.approx(0.75)
    assert top["dynamics"]["best_step_fraction_std"] == pytest.approx(0.25)
    assert top["dynamics"]["unstable_seed_rate"] == pytest.approx(0.5)
    assert backend["dynamics_overview"]["unstable_seed_rate"] == pytest.approx(0.5)
    assert backend["dynamics_overview"]["mean_std_best_metric"] == pytest.approx(0.06)
    assert backend["dynamics_overview"]["mean_std_best_step"] == pytest.approx(25.0)
    assert backend["dynamics_overview"]["mean_validation_runtime_s"] is not None


def test_grouped_cv_dynamics_rejects_stale_exact_class_diagnostics(tmp_path):
    metrics_path = tmp_path / "fold_metrics.json"
    metrics_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="n_val_exact_classes"):
        _summarize_grouped_cv_trial(
            fold_runs=[
                {
                    "metrics_path": str(metrics_path),
                    "diagnostics": {"n_val_exact_classes": 2},
                }
            ],
            selection_metric="auroc",
            tail_points=3,
            run={},
        )
