#!/usr/bin/env python3
"""Score the held-out evaluation set through one trained checkpoint.

paper_16 is the held-out evaluation set: the 16 InterpBench pairs that appear nowhere in training or cross-validation, and that the reported table is computed on.
The checkpoint is loaded once and every case is streamed through it, so this fits on one GPU.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import textwrap
import time

from mi.data.runtime_interpbench_feature_store import (
    select_runtime_interpbench_case_stores,
)
from mi.evaluation.runtime_timing import (
    METRICS_STAGE,
    STAGE_TIMING_FILENAME,
    RuntimeTimingRecorder,
    runtime_timing_stages,
    synchronize_runtime_devices,
)
from mi.evaluation.official_interpbench_evaluation import (
    OfficialInterpBenchEvaluationConfig,
    evaluate_official_interpbench_scores,
)
from mi.evaluation.official_interpbench_line_graph import (
    persist_raw_graph_artifact,
    predict_official_interpbench_score_vector,
)
from mi.evaluation.official_source_checkout import build_official_source_checkout_provenance
from mi.file_io import atomic_write_text
from mi.importance.training.line_graph_experiment import (
    load_line_graph_backend_setup_from_checkpoint,
)
from mi.utils.paths import get_repo_root
from scripts.line_graph.line_graph_eval_utils import (
    build_runtime_interpbench_sampled_eval_identity,
)
from scripts.line_graph.log_post_hpo_contract import (
    canonical_paper_16_case_ids,
    load_evaluation_plan,
    plan_row,
    require_evaluation_runtime_data_identity,
)
from scripts.line_graph.utils import build_source_checkout_provenance


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--plan",
        required=True,
        help="Evaluation plan written by the post-hpo stage.",
    )
    parser.add_argument(
        "--task-index",
        required=True,
        type=int,
        help="Row of the plan to run, as a zero-based index.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Trained checkpoint to score the held-out set through.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write the per-case metrics and the summary into.",
    )
    parser.add_argument(
        "--raw-graph-dir",
        required=True,
        help="Directory holding the staged benchmark graphs.",
    )
    parser.add_argument(
        "--model-cache-dir",
        required=True,
        help="Directory holding the downloaded models.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--runtime-feature-device",
        default="cuda:0",
        help="Device to materialize features on, when they are not already cached.",
    )
    parser.add_argument(
        "--support-materialize-batch-size",
        type=int,
        required=True,
        help="Batch size for building each case's support features.",
    )
    return parser


def _one_case_store(
    *,
    case_id: str,
    batch_size: int,
    materialize_device: str,
):
    store = select_runtime_interpbench_case_stores(
        case_ids=[case_id],
        batch_size=batch_size,
        materialize_device=materialize_device,
    )[case_id]
    identity = build_runtime_interpbench_sampled_eval_identity(
        case_ids=[case_id],
        example_count=100,
        support_splits=("val",),
    )
    return store, identity


def _sum_timing_payloads(
    timings: Sequence[Mapping[str, object]],
    *,
    metadata: Mapping[str, object],
) -> dict[str, object]:
    recorder = RuntimeTimingRecorder(metadata=metadata)
    for timing in timings:
        for stage, elapsed_s in runtime_timing_stages(timing).items():
            recorder.add(stage, elapsed_s)
    return recorder.to_dict()


def _materialization_summary(
    timings: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    metadata = [timing.get("metadata") for timing in timings]
    if not all(isinstance(item, Mapping) for item in metadata):
        raise ValueError("Runtime materialization timing lacks metadata.")
    total_s = sum(float(timing["total_s"]) for timing in timings)
    return {
        "schema_version": 1,
        "total_s": total_s,
        "stages": {"runtime_case_materialization_s": total_s},
        "metadata": {
            "case_count": len(timings),
            "materialization_count": sum(
                int(item["materialization_count"]) for item in metadata
            ),
            "cache_hit_count": sum(int(item["cache_hit_count"]) for item in metadata),
        },
    }


def _write_stage_timing(
    output_dir: Path,
    *,
    outer_elapsed_s: float,
    row: Mapping[str, object],
    case_timings: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    materialization_timings = [
        timing["runtime_case_materialization"]
        for timing in case_timings.values()
    ]
    prediction_evaluation_timings = [
        timing["prediction_evaluation"]
        for timing in case_timings.values()
    ]
    if not all(isinstance(item, Mapping) for item in materialization_timings):
        raise ValueError("Runtime case materialization timing is malformed.")
    if not all(isinstance(item, Mapping) for item in prediction_evaluation_timings):
        raise ValueError("Prediction/evaluation timing is malformed.")
    payload: dict[str, object] = {
        "schema_version": 1,
        "scope": "log_post_hpo_paper_16_evaluation",
        "task_index": row["task_index"],
        "arm_name": row["arm_name"],
        "seed": row["seed"],
        "case_count": len(case_timings),
        "outer_interval": "main_entry_through_paper_16_evaluation",
        "outer_elapsed_s": float(outer_elapsed_s),
        "runtime_case_materialization": _materialization_summary(
            materialization_timings
        ),
        "prediction_evaluation": _sum_timing_payloads(
            prediction_evaluation_timings,
            metadata={
                "operation": "prediction_and_official_evaluation",
                "case_count": len(case_timings),
            },
        ),
        "cases": {
            case_id: dict(timing)
            for case_id, timing in sorted(case_timings.items())
        },
    }
    atomic_write_text(
        output_dir / STAGE_TIMING_FILENAME,
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n",
    )
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    outer_started_at = time.perf_counter()
    args = build_parser().parse_args(argv)
    if args.device != "cuda:0" or args.runtime_feature_device != "cuda:0":
        raise ValueError("Official LoG evaluation and feature extraction require cuda:0.")
    plan = load_evaluation_plan(args.plan)
    row = plan_row(plan, args.task_index)
    execution = plan.get("execution_identity")
    feature = execution.get("feature_contract") if isinstance(execution, Mapping) else None
    storage = execution.get("storage") if isinstance(execution, Mapping) else None
    if not isinstance(feature, Mapping) or not isinstance(storage, Mapping):
        raise ValueError("Post-HPO plan lacks feature or storage identity.")
    batch_size = int(feature["runtime_feature_batch_size"])
    if args.support_materialize_batch_size != batch_size:
        raise ValueError("Evaluation support batch size differs from the plan.")
    model_cache_dir = Path(args.model_cache_dir).expanduser().resolve()
    if str(model_cache_dir) != str(
        Path(str(storage["persistent_model_cache_root"])).expanduser().resolve()
    ):
        raise ValueError("Official model cache differs from the persistent profile path.")
    evaluation_case_ids = canonical_paper_16_case_ids()
    observed_runtime_data_identity = build_runtime_interpbench_sampled_eval_identity(
        case_ids=evaluation_case_ids,
        example_count=100,
        support_splits=("val",),
    )
    require_evaluation_runtime_data_identity(plan, observed_runtime_data_identity)
    checkpoint = Path(args.checkpoint).expanduser().resolve(strict=True)
    checkpoint_payload, setup = load_line_graph_backend_setup_from_checkpoint(
        checkpoint,
        device=args.device,
    )
    output_dir = Path(args.output_dir).expanduser().resolve()
    raw_graph_dir = Path(args.raw_graph_dir).expanduser().resolve()
    if output_dir.exists() or raw_graph_dir.exists():
        raise FileExistsError("Official evaluation directories must be fresh.")
    output_dir.mkdir(parents=True, exist_ok=False)
    raw_graph_dir.mkdir(parents=True, exist_ok=False)
    repo = get_repo_root().resolve()
    official_source = build_official_source_checkout_provenance(
        repo,
        base_source_checkout=build_source_checkout_provenance,
    )
    git = official_source.get("git")
    if not isinstance(git, Mapping):
        raise ValueError("Official evaluator source lacks Git identity.")
    case_timings: dict[str, dict[str, object]] = {}
    for case_id in evaluation_case_ids:
        synchronize_runtime_devices(args.device)
        case_started_at = time.perf_counter()
        timing = RuntimeTimingRecorder(
            device=args.device,
            metadata={"case_id": case_id},
        )
        store, feature_identity = _one_case_store(
            case_id=case_id,
            batch_size=batch_size,
            materialize_device=args.runtime_feature_device,
        )
        raw_graph, score_vector = predict_official_interpbench_score_vector(
            setup=setup,
            checkpoint_payload=checkpoint_payload,
            checkpoint_path=checkpoint,
            store=store,
            plan=plan,
            row=row,
            device=args.device,
            eval_example_count=int(feature["official_eval_example_count"]),
            support_materialize_batch_size=batch_size,
            feature_identity=feature_identity,
            timing=timing,
        )
        raw_graph_path = persist_raw_graph_artifact(
            raw_graph,
            raw_graph_dir / f"{case_id}.pt",
        )
        with timing.stage(METRICS_STAGE):
            evaluate_official_interpbench_scores(
                raw_graph=raw_graph,
                score_vector=score_vector,
                config=OfficialInterpBenchEvaluationConfig(
                    output_path=output_dir / f"{case_id}.json",
                    raw_graph_path=raw_graph_path,
                    model_cache_dir=model_cache_dir,
                    source_checkout=official_source,
                    expected_repository_sha=str(git["commit"]),
                    device=args.device,
                ),
            )
        synchronize_runtime_devices(args.device)
        case_timings[case_id] = {
            "outer_elapsed_s": time.perf_counter() - case_started_at,
            "runtime_case_materialization": store.runtime_materialization_timing(),
            "prediction_evaluation": timing.to_dict(),
        }
    synchronize_runtime_devices(args.device)
    _write_stage_timing(
        output_dir,
        outer_elapsed_s=time.perf_counter() - outer_started_at,
        row=row,
        case_timings=case_timings,
    )


if __name__ == "__main__":
    main()
