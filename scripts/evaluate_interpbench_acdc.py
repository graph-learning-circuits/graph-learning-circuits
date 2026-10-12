"""Select ACDC circuits on validation data and evaluate them on test data.

If no circuit in the ACDC sweep keeps at most 0.1% of the edges, the script runs
ACDC again with thresholds of 1,000, 10,000, 100,000, and 1,000,000, and stops at
the first threshold whose circuit does.
With ``--edge-roc all-circuits``, the script uses only the 16 circuits of the sweep
and builds the edge ROC curve from them.
CMD and CPR then use the full model at sparsity level 1 and the empty circuit at each
level that no circuit fits.
"""

import argparse
import json
import math
from pathlib import Path

from mi.evaluation.interpbench_baseline_production import (
    THRESHOLDED_CIRCUIT_OUTPUT_KIND,
    run_official_baseline_cell,
)
from mi.evaluation.interpbench_behavior import BEHAVIORAL_PROTOCOL, load_case_runtime
from mi.evaluation.interpbench_mib_cmd_cpr import (
    BinaryCircuitCandidate,
    _select_binary_portfolio,
    evaluate_binary_circuit_portfolio,
    raw_binary_scores_from_native_circuit,
    structural_membership,
)
from mi.evaluation.interpbench_structural import (
    add_edge_roc_argument,
    binary_sweep_curve,
    summarize_circuit_curve,
)
from mi.file_io import atomic_write_json


def _additional_candidate(
    folder: Path, record: dict, threshold: float
) -> BinaryCircuitCandidate:
    retained = json.loads((folder / "result.json").read_text())
    expected_settings = {**record["settings"], "threshold": threshold}
    for field in ("sweep_parameter", "sweep_values", "data_replicate"):
        if field not in retained.get("settings", {}):
            expected_settings.pop(field, None)
    if (
        retained.get("method_output_kind") != THRESHOLDED_CIRCUIT_OUTPUT_KIND
        or retained.get("settings") != expected_settings
        or retained.get("sampling") != record["sampling"]
    ):
        raise ValueError(
            f"The ACDC run at threshold {threshold:g} does not match the settings, sampling, or output kind of the sweep."
        )
    native = json.loads((folder / "native_circuit.json").read_text())
    return BinaryCircuitCandidate.from_native(f"threshold_{threshold:g}", native)


def _sweep_candidates(native_root: Path, record: dict) -> list[BinaryCircuitCandidate]:
    candidates = []
    for run in record["official_evaluation"]["runs"]:
        name = f"setting-{run['setting_index']:02d}"
        native = json.loads(
            (native_root / "artifacts" / name / "native_circuit.json").read_text()
        )
        candidates.append(BinaryCircuitCandidate.from_native(name, native))
    return candidates


def _retained_candidates(
    native_root: Path,
    output: Path,
    record: dict,
) -> tuple[list[BinaryCircuitCandidate], dict[float, BinaryCircuitCandidate]]:
    candidates = _sweep_candidates(native_root, record)
    additional = {}
    for root in dict.fromkeys((native_root.resolve(), output.resolve())):
        for folder in sorted((root / "additional-thresholds").glob("*")):
            if not folder.is_dir():
                continue
            threshold = float(folder.name)
            if not math.isfinite(threshold) or threshold <= 0:
                raise ValueError(
                    f"Expected a finite positive ACDC threshold, got {folder.name}."
                )
            candidate = _additional_candidate(folder, record, threshold)
            if threshold in additional and candidate != additional[threshold]:
                raise ValueError(
                    f"Conflicting ACDC circuits at threshold {threshold:g}."
                )
            additional[threshold] = candidate
    candidates.extend(additional[threshold] for threshold in sorted(additional))
    return candidates, additional


def _ground_truth_size_point(
    points: dict[str, dict], faithfulness: dict[str, float], tie_seed: int
) -> dict:
    """Select the ACDC circuit with the best validation faithfulness among circuits with at most as many edges as the ground-truth circuit.

    ``points`` maps each circuit ID to the result of ``structural_membership``.
    """
    sizes = {
        key: sum(
            point["official_evaluation"]["edges"][name]
            for name in ("true_positive_count", "false_positive_count")
        )
        for key, point in points.items()
    }
    first = next(iter(points.values()))["official_evaluation"]["edges"]
    ground_truth_edges = first["true_positive_count"] + first["false_negative_count"]
    (chosen,), _, _ = _select_binary_portfolio(
        {key: (faithfulness[key], size) for key, size in sizes.items()},
        retained_candidate_ids=tuple(points),
        total_native_edges=ground_truth_edges,
        tie_seed=tie_seed,
        percentages=(1.0,),
    )
    return {"candidate_id": chosen, **points[chosen]}


def _sparsity_level_curve(context, candidates, portfolio, tie_seed: int) -> dict:
    """Evaluate the circuits that ``portfolio`` selects and the circuit at the size of the ground-truth circuit."""
    structural = {}
    for candidate in candidates:
        selected = (
            raw_binary_scores_from_native_circuit(
                candidate, graph_data=context.graph_data
            )
            .int()
            .tolist()
        )
        structural[candidate.candidate_id] = structural_membership(context, selected)
    points = [
        {"fraction": fraction, "candidate_id": candidate_id, **structural[candidate_id]}
        for fraction, candidate_id in zip(
            portfolio.percentages, portfolio.selected_candidate_ids, strict=True
        )
    ]
    return {
        "points": points,
        "ground_truth_size": _ground_truth_size_point(
            structural, portfolio.validation_faithfulness_by_candidate, tie_seed
        ),
        "summary": summarize_circuit_curve(points, native_acdc=True),
        "budget_unit": "native_edge",
        "rounding": "floor",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-root",
        type=Path,
        required=True,
        help="ACDC sweep directory, including runs saved in additional-thresholds/THRESHOLD.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    add_edge_roc_argument(parser)
    args = parser.parse_args()
    record = json.loads((args.native_root / "result.json").read_text())
    if record["method_id"] != "acdc":
        raise ValueError("Expected the result of an ACDC sweep.")
    all_circuits = args.edge_roc == "all-circuits"
    if all_circuits:
        candidates, additional = _sweep_candidates(args.native_root, record), {}
    else:
        candidates, additional = _retained_candidates(
            args.native_root, args.output, record
        )
    runtime = load_case_runtime(case_id=record["case_id"], device=args.device)
    smallest_limit = int(0.001 * len(runtime.context.graph_data.edge_to_idx))
    thresholds = () if all_circuits else (1_000.0, 10_000.0, 100_000.0, 1_000_000.0)
    for threshold in thresholds:
        if any(
            int(
                raw_binary_scores_from_native_circuit(
                    candidate, graph_data=runtime.context.graph_data
                )
                .sum()
                .item()
            )
            <= smallest_limit
            for candidate in candidates
        ):
            break
        if threshold in additional:
            continue
        folder = args.output / "additional-thresholds" / f"{threshold:g}"
        settings = {**record["settings"], "threshold": threshold}
        produced = run_official_baseline_cell(
            case_id=record["case_id"],
            method_id="acdc",
            settings=settings,
            output_dir=folder,
            device=args.device,
        )
        atomic_write_json(folder / "result.json", produced, allow_nan=False)
        candidate = _additional_candidate(folder, record, threshold)
        candidates.append(candidate)
        additional[threshold] = candidate
    portfolio = evaluate_binary_circuit_portfolio(
        runtime.context.patch_model,
        runtime.context.patch_model,
        candidates=candidates,
        graph_data=runtime.context.graph_data,
        validation_dataloader=runtime.behavior_splits.validation.dataloader,
        test_dataloader=runtime.behavior_splits.test.dataloader,
        validation_metric=runtime.metric,
        test_metric=runtime.metric,
        tie_seed=record["seed"],
        endpoints=all_circuits,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "behavioral_protocol": BEHAVIORAL_PROTOCOL,
        "evaluation_settings": runtime.settings,
        "case_id": record["case_id"],
        "method_id": "acdc",
        "seed": record["seed"],
        "sampler": "native_circuit",
        "score_semantics": "binary_membership",
        "structural_curve": binary_sweep_curve(record["official_evaluation"]["runs"])
        if all_circuits
        else _sparsity_level_curve(
            runtime.context, candidates, portfolio, record["seed"]
        ),
        "additional_thresholds_for_size_coverage": sorted(additional),
        "behavioral_curve": portfolio.to_dict(),
    }
    (args.output / "evaluation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
