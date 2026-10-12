"""Select a Subnetwork Probing regularization strength on validation data and evaluate it on test data.

For raw and absolute scores separately, the script selects the regularization strength
with the lowest validation CMD minus CPR.
With ``--edge-roc all-circuits``, the script uses raw scores with top-k sampling and
builds the edge ROC curve from the 16 circuits of the sweep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mi.evaluation.interpbench_behavior import BEHAVIORAL_PROTOCOL, load_case_runtime
from mi.evaluation.interpbench_sp import (
    evaluate_sp_gate_curve,
    load_sp_model,
    sp_structural_curve,
    sp_validation_trajectory,
)
from mi.evaluation.interpbench_structural import (
    add_edge_roc_argument,
    binary_sweep_curve,
)
from scripts.run_baselines import PUBLISHED_SWEEP_VALUES

SCORE_TRANSFORMS = ("identity", "absolute")


def evaluate_sweep(
    native_root: Path,
    output: Path,
    *,
    device: str,
    sampler: str,
    edge_roc: str = "sparsity-levels",
) -> None:
    recovery = json.loads((native_root / "result.json").read_text())
    identity = (recovery["method_id"], recovery["case_id"], recovery["seed"])
    runtime = load_case_runtime(
        case_id=identity[1],
        device=device,
        examples_per_split=100,
        batch_size=32,
    )
    transforms = SCORE_TRANSFORMS
    if edge_roc == "all-circuits":
        sampler, transforms = "top_k", SCORE_TRANSFORMS[:1]
    for score_transform in transforms:
        validation = []
        for index, coefficient in enumerate(PUBLISHED_SWEEP_VALUES):
            folder = native_root / "artifacts" / f"setting-{index:02d}"
            record = recovery["official_evaluation"]["runs"][index]
            retained = torch.load(
                folder / "native_gates.pt", weights_only=True, map_location="cpu"
            )
            if (
                record["setting_index"] != index
                or retained["regularization_coefficient"] != coefficient
                or retained["method_id"] != identity[0]
            ):
                raise ValueError(
                    "The Subnetwork Probing sweep does not match the sweep values of the InterpBench release."
                )
            masked = load_sp_model(runtime.task.model, retained)
            curve = evaluate_sp_gate_curve(
                masked,
                dataloader=runtime.behavior_splits.validation.dataloader,
                metric=runtime.metric,
                sampler=sampler,
                score_transform=score_transform,
            )
            losses = retained["training_losses"].double()
            validation.append(
                {
                    "setting_index": index,
                    "regularization_coefficient": coefficient,
                    "curve": curve,
                    "objective": curve["cmd"] - curve["cpr"],
                    "first_100_training_loss_mean": losses[:100].mean(0).tolist(),
                    "last_100_training_loss_mean": losses[-100:].mean(0).tolist(),
                }
            )
        chosen = min(
            validation, key=lambda row: (row["objective"], row["setting_index"])
        )
        destination = (
            output
            / score_transform
            / sampler
            / identity[0]
            / identity[1]
            / f"s{identity[2]}"
        )
        destination.mkdir(parents=True, exist_ok=True)
        selection = {
            "method_id": identity[0],
            "case_id": identity[1],
            "seed": identity[2],
            "sampler": sampler,
            "score_transform": score_transform,
            "selected_setting_index": chosen["setting_index"],
            "criterion": "validation CMD minus CPR over one complete score curve",
            "tie_break": "lowest setting index",
            "validation": validation,
            "training_loss_columns": ["task_target_loss", "regularization"],
        }
        (destination / "selection.json").write_text(
            json.dumps(selection, indent=2, allow_nan=False) + "\n"
        )
        selected_folder = (
            native_root / "artifacts" / f"setting-{chosen['setting_index']:02d}"
        )
        retained = torch.load(
            selected_folder / "native_gates.pt",
            weights_only=True,
            map_location="cpu",
        )
        masked = load_sp_model(runtime.task.model, retained)
        result = {
            "behavioral_protocol": BEHAVIORAL_PROTOCOL,
            "score_semantics": "native_gate_logit",
            "score_transform": score_transform,
            "evaluation_settings": runtime.settings,
            "method_id": identity[0],
            "case_id": identity[1],
            "seed": identity[2],
            "sampler": sampler,
            "selected_setting_index": chosen["setting_index"],
            "behavioral_curve": evaluate_sp_gate_curve(
                masked,
                dataloader=runtime.behavior_splits.test.dataloader,
                metric=runtime.metric,
                sampler=sampler,
                score_transform=score_transform,
            ),
            "structural_curve": binary_sweep_curve(
                recovery["official_evaluation"]["runs"]
            )
            if edge_roc == "all-circuits"
            else sp_structural_curve(
                masked,
                runtime.context,
                sampler=sampler,
                score_transform=score_transform,
            ),
            "validation_clean_model_loss_trajectory": sp_validation_trajectory(
                masked,
                retained,
                dataloader=runtime.behavior_splits.validation.dataloader,
                metric=runtime.metric,
            ),
        }
        (destination / "evaluation.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sampler", required=True, choices=("top_k", "greedy"))
    add_edge_roc_argument(parser)
    args = parser.parse_args()
    evaluate_sweep(
        args.native_root,
        args.output,
        device=args.device,
        sampler=args.sampler,
        edge_roc=args.edge_roc,
    )


if __name__ == "__main__":
    main()
