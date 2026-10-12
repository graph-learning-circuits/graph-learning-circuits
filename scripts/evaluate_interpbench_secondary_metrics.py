"""Evaluate the edge scores of one case on its validation or test examples."""

import argparse
import json
from pathlib import Path

import torch

from mi.evaluation.interpbench_behavior import BEHAVIORAL_PROTOCOL, load_case_runtime
from mi.evaluation.interpbench_mib_cmd_cpr import (
    evaluate_mib_structural_curve,
    evaluate_official_mib_score_vector,
    mib_scores,
)
from mi.evaluation.interpbench_structural import add_edge_roc_argument
from mi.evaluation.official_interpbench_evaluation import complete_structural_curve


def _all_circuit_curves(runtime, scores, *, semantics, split):
    """Return the edge ROC curve over all score thresholds, and CMD and CPR with top-k sampling.

    The ROC curve ranks EAP and EAP-IG edges by absolute score.
    CMD and CPR rank GCL and PGExplainer edges by their inclusion probabilities.
    They rank EAP and EAP-IG edges by absolute score for CMD and by signed score for CPR.
    """
    signed = semantics == "signed_attribution"
    arguments = dict(
        raw_scores=scores.sigmoid() if semantics == "keep_logit" else scores,
        graph_data=runtime.context.graph_data,
        dataloader=getattr(runtime.behavior_splits, split).dataloader,
        metric=runtime.metric,
    )
    behavior = evaluate_official_mib_score_vector(
        runtime.context.ll_model, **arguments
    ).to_dict()
    if signed:
        absolute = evaluate_official_mib_score_vector(
            runtime.context.ll_model, score_transform="absolute", **arguments
        ).to_dict()
        for name in (
            "cmd",
            "cmd_faithfulnesses",
            "cmd_selected_raw_edge_indices",
            "cmd_example_scores",
        ):
            behavior[name] = absolute[name]
    behavior["score_transform"] = {
        "cmd": "absolute" if signed else "identity",
        "cpr": "identity",
    }
    structural = complete_structural_curve(
        runtime.context, scores.abs() if signed else scores
    )
    return structural, behavior


def evaluate_score_record(
    payload,
    *,
    runtime,
    method_id,
    seed,
    semantics,
    sampler,
    split="test",
    score_transform="identity",
    edge_roc="sparsity-levels",
):
    """Evaluate one score record on the validation or test examples of its case.

    With ``edge_roc="all-circuits"``, the function uses top-k sampling and ignores
    ``sampler`` and ``score_transform``.
    """
    if split not in ("validation", "test"):
        raise ValueError("Evaluation split must be 'validation' or 'test'.")
    if str(payload["case_id"]) != str(runtime.context.case_id):
        raise ValueError("Score record and loaded model belong to different cases.")
    for key, expected in (
        ("method_id", method_id),
        ("seed", seed),
        ("score_semantics", semantics),
    ):
        if key in payload and payload[key] != expected:
            raise ValueError(f"Score record and requested evaluation differ in {key}.")
    if tuple(payload["ordered_edge_identities"]) != runtime.context.raw_edge_identities:
        raise ValueError(
            "The edges of the score record do not match the edges of the loaded model."
        )
    raw = torch.tensor(payload["scores"], dtype=torch.float64)
    exported = mib_scores(raw, semantics=semantics)
    if edge_roc == "all-circuits":
        structural, behavior = _all_circuit_curves(
            runtime, exported, semantics=semantics, split=split
        )
        sampler, score_transform = "top_k", behavior["score_transform"]["cmd"]
    else:
        structural = evaluate_mib_structural_curve(
            runtime.context,
            exported,
            sampler=sampler,
            score_transform=score_transform,
        )
        behavior = evaluate_official_mib_score_vector(
            runtime.context.ll_model,
            raw_scores=exported,
            graph_data=runtime.context.graph_data,
            dataloader=getattr(runtime.behavior_splits, split).dataloader,
            metric=runtime.metric,
            sampler=sampler,
            score_transform=score_transform,
        ).to_dict()
    result = {
        "behavioral_protocol": BEHAVIORAL_PROTOCOL,
        "evaluation_settings": runtime.settings,
        "case_id": str(payload["case_id"]),
        "method_id": method_id,
        "seed": seed,
        "score_semantics": semantics,
        "score_transform": score_transform,
        "sampler": sampler,
        "evaluation_split": split,
        "structural_curve": structural,
        "behavioral_curve": behavior,
    }
    if "producer" in payload:
        result["producer"] = payload["producer"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--method-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--sampler", required=True, choices=("top_k", "greedy"))
    parser.add_argument(
        "--score-transform", choices=("identity", "absolute"), default="identity"
    )
    parser.add_argument(
        "--semantics",
        required=True,
        choices=("signed_attribution", "keep_probability", "keep_logit"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    add_edge_roc_argument(parser)
    args = parser.parse_args()
    payload = json.loads(args.scores.read_text())
    runtime = load_case_runtime(case_id=str(payload["case_id"]), device=args.device)
    result = evaluate_score_record(
        payload,
        runtime=runtime,
        method_id=args.method_id,
        seed=args.seed,
        semantics=args.semantics,
        sampler=args.sampler,
        split=args.split,
        score_transform=args.score_transform,
        edge_roc=args.edge_roc,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
