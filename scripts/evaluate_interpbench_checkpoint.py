#!/usr/bin/env python3
"""Evaluate a GCL checkpoint on the held-out cases.

The script evaluates raw and absolute scores with top-k and backward greedy sampling.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from mi.data.feature_source import (
    FEATURE_SOURCE_RUNTIME,
    configure_runtime_feature_jax_platform_for_argv,
)

configure_runtime_feature_jax_platform_for_argv(
    sys.argv,
    default_feature_source=FEATURE_SOURCE_RUNTIME,
)

from mi.data.feature_bank import INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT
from mi.data.interpbench_program_analysis import heldout_case_ids
from mi.data.runtime_interpbench_feature_store import (
    select_runtime_interpbench_case_stores,
)
from mi.evaluation.interpbench_behavior import load_case_runtime
from mi.evaluation.official_interpbench_prediction import (
    predict_official_interpbench_score_vector,
)
from mi.file_io import atomic_write_json
from mi.importance.training.graph_learner import (
    load_line_graph_backend_setup_from_checkpoint,
)
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    active_structural_split_name,
    check_structural_split_name,
    heldout_set_name,
    select_structural_split,
    structural_split_record_identity,
)
from scripts.evaluate_interpbench_secondary_metrics import evaluate_score_record

SUMMARY_FILENAME = "heldout_evaluation.json"
DEFAULT_RUNTIME_FEATURE_BATCH_SIZE = 8
SAMPLERS = ("top_k", "greedy")
SCORE_TRANSFORMS = ("identity", "absolute")


def resolve_case_ids(raw_case_ids: str) -> tuple[str, ...]:
    """Return the requested held-out cases, or all held-out cases if none are given."""
    heldout = heldout_case_ids()
    if not str(raw_case_ids).strip():
        return heldout
    case_ids = tuple(
        part.strip() for part in str(raw_case_ids).split(",") if part.strip()
    )
    unknown = sorted(set(case_ids) - set(heldout))
    if not case_ids or len(set(case_ids)) != len(case_ids) or unknown:
        raise ValueError(
            "--case-ids must be a non-empty subset of the held-out set of split "
            f"{active_structural_split_name()!r}. Unknown cases: {unknown}."
        )
    return case_ids


def _checkpoint_metadata(payload: Mapping[str, object], seed: int) -> dict[str, object]:
    trainer = payload.get("trainer_config")
    if (
        isinstance(trainer, Mapping)
        and "seed" in trainer
        and int(trainer["seed"]) != int(seed)
    ):
        raise ValueError("Requested seed differs from the checkpoint's training seed.")
    fields = (
        "backend",
        "modular_selection",
        "checkpoint_policy",
        "best_step",
        "trainer_config",
    )
    return {key: payload[key] for key in fields if key in payload}


def _checkpoint_selection(
    checkpoint: Path,
    payload: Mapping[str, object],
    selection: Mapping[str, object] | None,
    method_id: str,
    seed: int,
) -> dict[str, object]:
    """Check that a checkpoint matches the training settings recorded for it.

    Returns the recorded selection fields.
    """
    if selection is None:
        selection = json.loads(checkpoint.with_name("result.json").read_text())
        if selection.get("checkpoint_relative_path") != checkpoint.name:
            raise ValueError(
                "The result.json next to the checkpoint names a different checkpoint."
            )
    if (
        selection.get("split_name") != active_structural_split_name()
        or selection.get("split_identity_sha256") != structural_split_record_identity()
    ):
        raise ValueError(
            "The recorded selection does not match the name and SHA-256 identifier of the active split."
        )
    hpo = payload["trainer_config"].get("hpo_selection", {})
    expected = {
        "arm_name": method_id,
        "seed": seed,
        "backend": payload["backend"],
        "modular_selection": payload["modular_selection"],
        "selected_config_idx": hpo.get("config_idx"),
        "selected_config": hpo.get("config"),
        "selected_common_step": hpo.get("selected_common_step"),
        "selected_score_transform": hpo.get("selected_score_transform"),
        "selected_sampler": hpo.get("selected_sampler"),
    }
    for key, value in expected.items():
        if value is None or selection.get(key) != value:
            raise ValueError(
                f"The checkpoint and recorded selection disagree on {key}."
            )
    common_step = expected["selected_common_step"]
    if (
        type(common_step) is not int
        or common_step <= 0
        or payload.get("best_step") != common_step
        or payload["trainer_config"].get("resolved_max_steps") != common_step
    ):
        raise ValueError(
            "The checkpoint was not trained for the selected training duration."
        )
    fields = (
        *expected,
        "manifest_id",
        "hpo_profile",
        "operator",
        "selected_common_step",
        "selected_score_transform",
        "selected_sampler",
        "selection_rule",
        "split_name",
        "split_identity_sha256",
    )
    return {key: selection[key] for key in fields if key in selection}


def evaluate_checkpoint(
    *,
    checkpoint: str | Path,
    output_dir: str | Path,
    case_ids: Sequence[str],
    method_id: str,
    seed: int,
    selection: Mapping[str, object] | None = None,
    device: str = "cuda:0",
    runtime_feature_device: str = "cuda:0",
    eval_example_count: int = INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
    support_materialize_batch_size: int = DEFAULT_RUNTIME_FEATURE_BATCH_SIZE,
) -> dict[str, object]:
    """Predict edge scores for each case and evaluate them.

    Returns the summary that is also written to ``heldout_evaluation.json``.
    """
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError("Checkpoint evaluation requires distinct held-out cases.")
    checkpoint_path = Path(checkpoint).expanduser().resolve(strict=True)
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_payload, setup = load_line_graph_backend_setup_from_checkpoint(
        checkpoint_path,
        device=device,
    )
    if setup.modular_selection is None:
        raise ValueError("The checkpoint does not record its modular_selection.")
    metadata = _checkpoint_metadata(checkpoint_payload, seed)
    recorded_selection = _checkpoint_selection(
        checkpoint_path, checkpoint_payload, selection, method_id, seed
    )
    producer = {
        "checkpoint_name": checkpoint_path.name,
        "checkpoint_metadata": metadata,
        "selection": recorded_selection,
        "support_features": {
            "example_count": int(eval_example_count),
            "materialize_batch_size": int(support_materialize_batch_size),
        },
    }
    evaluations = {
        transform: {sampler: {} for sampler in SAMPLERS}
        for transform in SCORE_TRANSFORMS
    }
    score_paths = {}
    for case_id in case_ids:
        store = select_runtime_interpbench_case_stores(
            case_ids=[case_id],
            batch_size=support_materialize_batch_size,
            materialize_device=runtime_feature_device,
        )[case_id]
        _, score_vector = predict_official_interpbench_score_vector(
            setup=setup,
            store=store,
            device=device,
            eval_example_count=int(eval_example_count),
            support_materialize_batch_size=int(support_materialize_batch_size),
        )
        payload = {
            "case_id": str(case_id),
            "method_id": method_id,
            "seed": int(seed),
            "score_semantics": "keep_logit",
            "scores": score_vector.scores.tolist(),
            "ordered_edge_identities": list(score_vector.ordered_edge_identities),
            "producer": producer,
        }
        score_path = Path("scores") / f"{case_id}.json"
        atomic_write_json(output_path / score_path, payload, allow_nan=False)
        score_paths[case_id] = score_path.as_posix()
        runtime = load_case_runtime(case_id=str(case_id), device=device)
        for transform in SCORE_TRANSFORMS:
            for sampler in SAMPLERS:
                record = evaluate_score_record(
                    payload,
                    runtime=runtime,
                    method_id=method_id,
                    seed=int(seed),
                    semantics="keep_logit",
                    sampler=sampler,
                    score_transform=transform,
                )
                path = (
                    Path(transform)
                    / sampler
                    / method_id
                    / str(case_id)
                    / f"s{seed}"
                    / "evaluation.json"
                )
                atomic_write_json(output_path / path, record, allow_nan=False)
                evaluations[transform][sampler][case_id] = path.as_posix()
    summary = {
        "schema_version": 3,
        "benchmark": "interpbench",
        "split_name": active_structural_split_name(),
        "evaluation_contract": heldout_set_name(),
        "method_id": method_id,
        "seed": int(seed),
        "producer": producer,
        "case_ids": list(case_ids),
        "score_relative_paths": score_paths,
        "evaluation_relative_paths": evaluations,
    }
    atomic_write_json(output_path / SUMMARY_FILENAME, summary, allow_nan=False)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--split",
        default=DEFAULT_STRUCTURAL_SPLIT_NAME,
        type=check_structural_split_name,
        help="Name of the evaluation split (default split_b).",
    )
    parser.add_argument(
        "--case-ids",
        default="",
        help="Comma-separated held-out case IDs. Defaults to all held-out cases of the split.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runtime-feature-device", default="cuda:0")
    parser.add_argument(
        "--eval-example-count",
        type=int,
        default=INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
    )
    parser.add_argument(
        "--support-materialize-batch-size",
        type=int,
        default=DEFAULT_RUNTIME_FEATURE_BATCH_SIZE,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    select_structural_split(args.split)
    summary = evaluate_checkpoint(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        case_ids=resolve_case_ids(args.case_ids),
        method_id=args.method_id,
        seed=args.seed,
        device=args.device,
        runtime_feature_device=args.runtime_feature_device,
        eval_example_count=args.eval_example_count,
        support_materialize_batch_size=args.support_materialize_batch_size,
    )
    print(f"Wrote evaluations for {len(summary['case_ids'])} held-out cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
