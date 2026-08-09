#!/usr/bin/env python3
"""Collect the five-seed held-out results into the reported summary.

paper_16 is the held-out evaluation set of 16 InterpBench pairs, and each selected configuration is retrained with five seeds and scored on all of them.
An incomplete set fails rather than being summarized as a partial mean.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path

from mi.evaluation.interpbench_runtime_contract import (
    require_clean_official_source_checkout,
)
from mi.evaluation.official_source_checkout import (
    build_official_source_checkout_provenance,
)
from mi.utils.paths import get_repo_root
from scripts.line_graph.log_post_hpo_contract import (
    EXPECTED_POST_HPO_ARM_COUNT,
    PROMOTION_SUMMARY_FIELDS,
    canonical_paper_16_case_ids,
    canonical_post_hpo_seeds,
    load_evaluation_plan,
    load_json_mapping,
    promotion_metadata,
)
from scripts.line_graph.utils import build_source_checkout_provenance


def load_official_interpbench_evaluation_artifact(
    path: Path | str,
) -> dict[str, object]:
    """Load one official result without importing evaluator runtime eagerly."""
    from mi.evaluation.official_interpbench_evaluation import (
        load_official_interpbench_evaluation_artifact as load_artifact,
    )

    return load_artifact(path)


def expected_line_graph_prediction_provenance(
    *,
    plan: Mapping[str, object],
    row: Mapping[str, object],
    checkpoint_sha256: str,
    feature_identity: Mapping[str, object],
) -> dict[str, object]:
    """Build prediction provenance without importing graph runtime eagerly."""
    from mi.evaluation.official_interpbench_line_graph import (
        expected_line_graph_prediction_provenance as build_provenance,
    )

    return build_provenance(
        plan=plan,
        row=row,
        checkpoint_sha256=checkpoint_sha256,
        feature_identity=feature_identity,
    )


def build_runtime_interpbench_sampled_eval_identity(
    *,
    case_ids: Sequence[str],
    example_count: int = 100,
    support_splits: Sequence[str] = ("val",),
) -> dict[str, object]:
    """Build feature identity without importing evaluation runtime eagerly."""
    from scripts.line_graph.line_graph_eval_utils import (
        build_runtime_interpbench_sampled_eval_identity as build_identity,
    )

    return build_identity(
        case_ids=case_ids,
        example_count=example_count,
        support_splits=support_splits,
    )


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
        "--output",
        required=True,
        help="Path to write the summary JSON to.",
    )
    return parser


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _metric(value: object, *, surface: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{surface} must be numeric.")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{surface} must lie in [0, 1].")
    return result


def current_evaluator_source_identity() -> dict[str, str]:
    """Return the clean source identity required of official case artifacts."""
    source = build_official_source_checkout_provenance(
        get_repo_root().resolve(),
        base_source_checkout=build_source_checkout_provenance,
    )
    require_clean_official_source_checkout(
        source,
        context="post-HPO aggregation",
    )
    git = source.get("git")
    source_tree = source.get("source_tree_digest")
    if not isinstance(git, Mapping) or not isinstance(
        source_tree,
        Mapping,
    ):
        raise ValueError("Post-HPO aggregation source identity is incomplete.")
    return {
        "repository_sha": str(git["commit"]),
        "source_tree_sha256": str(source_tree["sha256"]),
    }


def load_official_case_artifact(
    output_path: Path,
    *,
    case_id: str,
    raw_graph_path: Path,
    evaluator_source_identity: Mapping[str, str],
) -> dict[str, object]:
    """Load one complete official case and bind its raw-graph bytes."""
    payload = load_official_interpbench_evaluation_artifact(output_path)
    curve = payload.get("curve")
    provenance = payload.get("provenance")
    raw_graph = (
        provenance.get("raw_graph")
        if isinstance(provenance, Mapping)
        else None
    )
    observed_evaluator_source = (
        {
            key: provenance.get(key)
            for key in ("repository_sha", "source_tree_sha256")
        }
        if isinstance(provenance, Mapping)
        else None
    )
    if (
        payload.get("case_id") != case_id
        or payload.get("benchmark") != "interpbench"
        or not isinstance(curve, Mapping)
        or not isinstance(raw_graph, Mapping)
        or observed_evaluator_source != dict(evaluator_source_identity)
        or not raw_graph_path.is_file()
        or raw_graph.get("artifact_file_sha256")
        != _sha256_file(raw_graph_path)
    ):
        raise ValueError(
            f"Official case {case_id} or its raw graph is malformed."
        )
    return payload


def _official_case_metrics(
    output_path: Path,
    *,
    case_id: str,
    raw_graph_path: Path,
    expected_prediction: Mapping[str, object],
    evaluator_source_identity: Mapping[str, str],
) -> tuple[float, float]:
    payload = load_official_case_artifact(
        output_path,
        case_id=case_id,
        raw_graph_path=raw_graph_path,
        evaluator_source_identity=evaluator_source_identity,
    )
    curve = payload["curve"]
    provenance = payload.get("provenance")
    prediction = (
        provenance.get("prediction")
        if isinstance(provenance, Mapping)
        else None
    )
    if not isinstance(prediction, Mapping) or dict(
        prediction
    ) != dict(expected_prediction):
        raise ValueError(
            f"Official case {case_id} prediction provenance differs from its plan."
        )
    assert isinstance(curve, Mapping)
    return (
        _metric(curve.get("auroc"), surface=f"Case {case_id} AUROC"),
        _metric(
            curve.get("average_precision"),
            surface=f"Case {case_id} average precision",
        ),
    )


def load_promotion_summary(
    row: Mapping[str, object],
    *,
    plan: Mapping[str, object],
) -> dict[str, object]:
    """Load one promotion receipt and bind it to the plan and checkpoint bytes."""
    path = Path(str(row["promotion_summary_path"]))
    payload = load_json_mapping(path, surface="Promotion summary")
    if set(payload) != PROMOTION_SUMMARY_FIELDS:
        raise ValueError("Promotion summary has a noncanonical field set.")
    for field in (
        "task_index",
        "arm_name",
        "backend",
        "seed",
        "selected_config_idx",
        "selected_common_step",
    ):
        observed = payload.get(field)
        expected = row.get(field)
        if type(observed) is not type(expected) or observed != expected:
            raise ValueError(
                f"Promotion summary field {field!r} differs from its plan row."
            )
    checkpoint = Path(str(payload.get("checkpoint_path", "")))
    if (
        payload.get("schema_version") != 1
        or payload.get("status") != "complete"
        or payload.get("promotion_metadata") != promotion_metadata(plan, row)
        or not checkpoint.is_file()
        or checkpoint.parent != Path(str(row["train_output_dir"]))
        or checkpoint.suffix != ".pt"
        or payload.get("checkpoint_sha256") != _sha256_file(checkpoint)
    ):
        raise ValueError("Promotion summary or checkpoint differs from its plan.")
    return payload


def build_paper_16_feature_identities() -> dict[str, dict[str, object]]:
    """Build the exact per-case feature identities used for result validation."""
    return {
        case_id: build_runtime_interpbench_sampled_eval_identity(
            case_ids=[case_id],
            example_count=100,
            support_splits=("val",),
        )
        for case_id in canonical_paper_16_case_ids()
    }


def load_row_summary(
    row: Mapping[str, object],
    *,
    plan: Mapping[str, object],
    feature_identities: Mapping[str, Mapping[str, object]],
    evaluator_source_identity: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Load and verify one checkpoint's complete paper_16 evaluation."""
    if evaluator_source_identity is None:
        evaluator_source_identity = current_evaluator_source_identity()
    path = Path(str(row["evaluation_summary_path"]))
    payload = load_json_mapping(path, surface="Post-HPO row summary")
    for field in (
        "task_index",
        "arm_name",
        "backend",
        "seed",
        "selected_config_idx",
        "selected_common_step",
    ):
        observed = payload.get(field)
        expected = row.get(field)
        if type(observed) is not type(expected) or observed != expected:
            raise ValueError(
                f"Post-HPO summary field {field!r} differs from its plan row."
            )
    if (
        payload.get("status") != "complete"
        or payload.get("evaluation_contract") != "paper_16"
        or payload.get("case_ids")
        != list(canonical_paper_16_case_ids())
    ):
        raise ValueError("Post-HPO summary is not a complete paper_16 result.")
    promotion = load_promotion_summary(row, plan=plan)
    checkpoint = Path(str(payload.get("checkpoint_path", "")))
    if not checkpoint.is_file():
        raise ValueError("Promoted checkpoint is unavailable during aggregation.")
    checkpoint_sha256 = _sha256_file(checkpoint)
    if (
        checkpoint.parent != Path(str(row["train_output_dir"]))
        or checkpoint.suffix != ".pt"
        or payload.get("checkpoint_path") != promotion.get("checkpoint_path")
        or payload.get("checkpoint_sha256")
        != promotion.get("checkpoint_sha256")
        or payload.get("checkpoint_sha256") != checkpoint_sha256
    ):
        raise ValueError("Promoted checkpoint changed after evaluation.")
    cases = payload.get("cases")
    if not isinstance(cases, Mapping) or set(cases) != set(
        canonical_paper_16_case_ids()
    ):
        raise ValueError("Post-HPO summary lacks exact paper_16 coverage.")
    for case_id in canonical_paper_16_case_ids():
        case = cases[case_id]
        if not isinstance(case, Mapping):
            raise ValueError(f"Post-HPO case {case_id} is malformed.")
        output = Path(str(case.get("output_path", "")))
        raw_graph = Path(str(case.get("raw_graph_path", "")))
        if (
            output != Path(str(row["evaluation_output_dir"])) / f"{case_id}.json"
            or raw_graph
            != Path(str(row["raw_graph_output_dir"])) / f"{case_id}.pt"
            or not raw_graph.is_file()
        ):
            raise ValueError(f"Post-HPO case {case_id} artifacts are incomplete.")
        auroc, average_precision = _official_case_metrics(
            output,
            case_id=case_id,
            raw_graph_path=raw_graph,
            expected_prediction=expected_line_graph_prediction_provenance(
                plan=plan,
                row=row,
                checkpoint_sha256=checkpoint_sha256,
                feature_identity=feature_identities[case_id],
            ),
            evaluator_source_identity=evaluator_source_identity,
        )
        if (
            _metric(case.get("auroc"), surface=f"Case {case_id} AUROC")
            != auroc
            or _metric(
                case.get("average_precision"),
                surface=f"Case {case_id} average precision",
            )
            != average_precision
        ):
            raise ValueError(
                f"Post-HPO case {case_id} metrics differ from the official output."
            )
    macro = payload.get("macro_metrics")
    if not isinstance(macro, Mapping):
        raise ValueError("Post-HPO summary lacks macro metrics.")
    for metric_name in ("auroc", "average_precision"):
        expected = statistics.fmean(
            float(cases[case_id][metric_name])
            for case_id in canonical_paper_16_case_ids()
        )
        observed = _metric(
            macro.get(metric_name),
            surface=f"Macro {metric_name}",
        )
        if not math.isclose(
            observed,
            expected,
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise ValueError(
                f"Post-HPO macro {metric_name} differs from its cases."
            )
    return payload


def aggregate(plan: Mapping[str, object]) -> dict[str, object]:
    """Aggregate five complete seeds for every finalized arm in a plan."""
    rows = plan.get("rows")
    if (
        not isinstance(rows, list)
        or not rows
        or len(rows) % len(canonical_post_hpo_seeds()) != 0
    ):
        raise ValueError(
            "Post-HPO plan must contain five rows per finalized arm."
        )
    feature_identities = build_paper_16_feature_identities()
    evaluator_source_identity = current_evaluator_source_identity()
    by_arm: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Post-HPO plan contains a malformed row.")
        summary = load_row_summary(
            row,
            plan=plan,
            feature_identities=feature_identities,
            evaluator_source_identity=evaluator_source_identity,
        )
        by_arm.setdefault(str(row["arm_name"]), []).append(summary)
    science = plan.get("science_identity")
    winners = science.get("winners") if isinstance(science, Mapping) else None
    if (
        not isinstance(winners, list)
        or not winners
        or len(winners) > EXPECTED_POST_HPO_ARM_COUNT
        or len(rows) != len(winners) * len(canonical_post_hpo_seeds())
    ):
        raise ValueError(
            "Post-HPO plan must contain one science winner per five rows."
        )
    arm_names = [str(winner["arm_name"]) for winner in winners]
    if len(set(arm_names)) != len(arm_names) or set(by_arm) != set(arm_names):
        raise ValueError(
            "Post-HPO summaries do not cover every planned arm exactly once."
        )
    case_ids = canonical_paper_16_case_ids()
    arms: list[dict[str, object]] = []
    for arm_name in arm_names:
        summaries = sorted(by_arm[arm_name], key=lambda item: item["seed"])
        if [item["seed"] for item in summaries] != list(
            canonical_post_hpo_seeds()
        ):
            raise ValueError(f"Arm {arm_name!r} lacks the exact five seeds.")
        winner_identity = {
            (
                item["backend"],
                item["selected_config_idx"],
                item["selected_common_step"],
            )
            for item in summaries
        }
        if len(winner_identity) != 1:
            raise ValueError(f"Arm {arm_name!r} does not share one HPO winner.")
        per_case: dict[str, dict[str, float]] = {}
        for case_id in case_ids:
            aurocs = [
                float(item["cases"][case_id]["auroc"])
                for item in summaries
            ]
            average_precisions = [
                float(item["cases"][case_id]["average_precision"])
                for item in summaries
            ]
            per_case[case_id] = {
                "auroc_mean": statistics.fmean(aurocs),
                "auroc_population_std": statistics.pstdev(aurocs),
                "average_precision_mean": statistics.fmean(
                    average_precisions
                ),
                "average_precision_population_std": statistics.pstdev(
                    average_precisions
                ),
            }
        macro_aurocs = [
            float(item["macro_metrics"]["auroc"])
            for item in summaries
        ]
        macro_average_precisions = [
            float(item["macro_metrics"]["average_precision"])
            for item in summaries
        ]
        arms.append(
            {
                "arm_name": arm_name,
                "backend": summaries[0]["backend"],
                "selected_config_idx": summaries[0]["selected_config_idx"],
                "selected_common_step": summaries[0][
                    "selected_common_step"
                ],
                "seeds": list(canonical_post_hpo_seeds()),
                "macro_metrics": {
                    "auroc_mean": statistics.fmean(macro_aurocs),
                    "auroc_population_std": statistics.pstdev(macro_aurocs),
                    "average_precision_mean": statistics.fmean(
                        macro_average_precisions
                    ),
                    "average_precision_population_std": statistics.pstdev(
                        macro_average_precisions
                    ),
                },
                "per_case": per_case,
            }
        )
    if current_evaluator_source_identity() != evaluator_source_identity:
        raise ValueError("Post-HPO aggregation source changed during validation.")
    return {
        "schema_version": 1,
        "status": "complete",
        "hpo_profile": science["hpo_profile"],
        "evaluation_contract": "paper_16",
        "case_ids": list(case_ids),
        "selection_scope": "per_arm",
        "campaign_complete": len(arms) == EXPECTED_POST_HPO_ARM_COUNT,
        "arm_count": len(arms),
        "checkpoint_count": len(rows),
        "evaluation_count": len(rows) * len(case_ids),
        "arms": arms,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    payload = aggregate(load_evaluation_plan(args.plan))
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite LoG aggregate: {output}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(
                payload,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
