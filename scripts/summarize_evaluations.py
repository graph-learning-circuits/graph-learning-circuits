"""Summarize test evaluations over cases and seeds.

The module also provides the validation selection of raw or absolute scores and
top-k or backward greedy sampling that ``export_log_tables`` uses.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from mi.evaluation.interpbench_structural import (
    circuit_precision,
    summarize_circuit_curve,
)
from mi.evaluation.summary_statistics import replicate_statistics
from mi.utils.structural_splits import structural_split_paths

SCORE_TRANSFORMS = ("identity", "absolute")


def _selection_population(expected_case_seeds, case_weights):
    population = {
        str(case): tuple(seeds) for case, seeds in expected_case_seeds.items()
    }
    if not population or any(
        not seeds or len(set(seeds)) != len(seeds) for seeds in population.values()
    ):
        raise ValueError("Each validation case needs one or more distinct seeds.")
    weights = (
        {case: 1.0 for case in population}
        if case_weights is None
        else {case: float(weight) for case, weight in case_weights.items()}
    )
    if set(weights) != set(population) or any(
        not math.isfinite(weight) or weight <= 0 for weight in weights.values()
    ):
        raise ValueError(
            "Case weights must be positive and finite, with one weight for each case."
        )
    return population, weights


def _paired_validation_values(observations, population):
    rows = {}
    methods, criteria = set(), set()
    for row in observations:
        if row["evaluation_split"] != "validation":
            raise ValueError("Selection requires validation observations.")
        transform = row.get("score_transform")
        if transform not in SCORE_TRANSFORMS:
            raise ValueError(
                f"Expected score_transform 'identity' or 'absolute', got {transform!r}."
            )
        sampler = row["sampler"]
        if sampler not in ("top_k", "greedy"):
            raise ValueError(
                f"Expected sampling method 'top_k' or 'greedy', got {sampler!r}."
            )
        key = transform, sampler, str(row["case_id"]), row["seed"]
        if key in rows:
            raise ValueError(f"Duplicate validation observation: {key}.")
        value = float(row["value"])
        if not math.isfinite(value):
            raise ValueError("Validation observations must be finite.")
        rows[key] = value
        methods.add(row["method_id"])
        criteria.add(row["criterion"])
    if len(methods) != 1 or len(criteria) != 1:
        raise ValueError("Validation observations must have one method and criterion.")
    method, criterion = methods.pop(), criteria.pop()
    if criterion not in ("auroc", "cmd_minus_cpr"):
        raise ValueError(f"Unsupported validation criterion: {criterion}.")
    expected = {(case, seed) for case, seeds in population.items() for seed in seeds}
    if any(
        {key[2:] for key in rows if key[:2] == (transform, sampler)} != expected
        for transform in SCORE_TRANSFORMS
        for sampler in ("top_k", "greedy")
    ):
        raise ValueError(
            "Each combination of scores and sampling method must cover exactly the expected cases and seeds."
        )
    return method, criterion, rows


def select_validation_pipeline(
    observations, *, expected_case_seeds, case_weights=None
) -> dict:
    """Select raw or absolute scores and top-k or backward greedy sampling on validation data.

    The function averages the seeds of each case, then takes the weighted mean over
    cases. It maximizes AUROC or minimizes CMD minus CPR.
    """
    population, weights = _selection_population(expected_case_seeds, case_weights)
    method, criterion, rows = _paired_validation_values(observations, population)

    values = {
        transform: {
            sampler: sum(
                weights[case]
                * fmean(rows[transform, sampler, case, seed] for seed in seeds)
                for case, seeds in population.items()
            )
            / sum(weights.values())
            for sampler in ("top_k", "greedy")
        }
        for transform in SCORE_TRANSFORMS
    }
    transform, sampler = min(
        (
            (transform, sampler)
            for transform in SCORE_TRANSFORMS
            for sampler in ("top_k", "greedy")
        ),
        key=lambda candidate: (
            -values[candidate[0]][candidate[1]]
            if criterion == "auroc"
            else values[candidate[0]][candidate[1]]
        ),
    )
    return {
        "method_id": method,
        "score_transform": transform,
        "criterion": criterion,
        "evaluation_split": "validation",
        "population": [
            {"case_id": case, "seeds": list(seeds), "weight": weights[case]}
            for case, seeds in population.items()
        ],
        "aggregation": "mean seeds within case, then weighted mean across cases",
        "candidate_values": values,
        "selected_sampler": sampler,
        "tie_break": "identity before absolute, then top_k before greedy",
    }


def metrics(result: dict) -> dict[str, float]:
    """Return average precision, trapezoidal AUROC, CMD, CPR, and the precision and recall at each sparsity level and at the size of the ground-truth circuit.

    If the structural curve has no ``ground_truth_size`` entry, as for edge ROC curves
    over all circuits, the function reads the structural metrics from its summary.
    That summary also gives the rectangular AUROC, and it gives the precision and
    recall only at the size of the ground-truth circuit.
    """
    structural = result["structural_curve"]
    behavior = {
        name: float(result["behavioral_curve"][name]) for name in ("cmd", "cpr")
    }
    if "ground_truth_size" not in structural:
        names = (
            "average_precision",
            "trapezoidal_auroc",
            "rectangular_auroc",
            "precision_at_ground_truth_size",
            "recall_at_ground_truth_size",
        )
        return {**{name: structural["summary"][name] for name in names}, **behavior}
    curve = summarize_circuit_curve(
        structural["points"], native_acdc=result["sampler"] == "native_circuit"
    )
    values = {name: curve[name] for name in ("average_precision", "trapezoidal_auroc")}
    circuits = {f"{point['fraction']:g}": point for point in structural["points"]}
    circuits["ground_truth_size"] = structural["ground_truth_size"]
    for name, point in circuits.items():
        values[f"precision_at_{name}"] = circuit_precision(
            point["official_evaluation"]["edges"]
        )
        values[f"recall_at_{name}"] = point["tpr"]
    return {**values, **behavior}


def _record_identity(result: dict) -> tuple:
    if result.get("evaluation_split", "test") != "test":
        raise ValueError("Only test evaluation records may enter a result summary.")
    transform = result.get("score_transform")
    sampler = result["sampler"]
    if (sampler == "native_circuit" and transform is not None) or (
        sampler != "native_circuit" and transform not in SCORE_TRANSFORMS
    ):
        raise ValueError("Evaluation has an invalid score_transform.")
    structural = result["structural_curve"]
    return (
        result["behavioral_protocol"],
        result["score_semantics"],
        sampler,
        transform,
        structural["budget_unit"],
        structural["rounding"],
    )


def _expected_test_cells(cases: list[str], seeds: list[int]) -> set[tuple[str, int]]:
    if (
        not cases
        or not seeds
        or len(set(cases)) != len(cases)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Cases and seeds must be non-empty and distinct.")
    return {(case, seed) for case in cases for seed in seeds}


def _selected_setting(result: dict) -> int | None:
    index = result.get("selected_setting_index")
    if index is not None and type(index) is not int:
        raise ValueError("Selected setting index must be an integer.")
    return index


def summarize_records(
    records, *, method: str, cases: list[str], seeds: list[int]
) -> dict:
    """Summarize the test evaluation records of one method over cases and seeds.

    Raises ValueError if the records do not cover each case and seed exactly once.
    Also raises ValueError if the seeds of a case have different evaluation settings
    or if the records differ in the fields that ``_record_identity`` returns.
    """
    expected = _expected_test_cells(cases, seeds)
    rows, settings_by_case, producers, selected_settings = {}, {}, {}, {}
    identities = set()
    for result in records:
        identity = _record_identity(result)
        case, seed = str(result["case_id"]), result["seed"]
        if result["method_id"] != method or (case, seed) in rows:
            raise ValueError(
                "An evaluation record has a different method or repeats a case and seed."
            )
        settings = result["evaluation_settings"]
        if settings != settings_by_case.setdefault(case, settings):
            raise ValueError(
                f"Evaluation settings differ across seeds for case {case}."
            )
        rows[case, seed] = metrics(result)
        if "producer" in result:
            producers.setdefault(case, {})[str(seed)] = result["producer"]
        index = _selected_setting(result)
        if index is not None:
            selected_settings.setdefault(case, {})[str(seed)] = index
        identities.add(identity)
    if set(rows) != expected:
        raise ValueError(
            "Evaluations do not cover exactly the requested cases and seeds."
        )
    if len(identities) != 1:
        raise ValueError(
            "Evaluations of one method must share the same protocol and settings."
        )
    if selected_settings and sum(map(len, selected_settings.values())) != len(expected):
        raise ValueError("Selected settings do not cover every test case and seed.")
    if any(
        value is None or not math.isfinite(value)
        for row in rows.values()
        for value in row.values()
    ):
        raise ValueError("Evaluations contain an undefined or non-finite metric.")
    protocol, semantics, sampler, transform, budget, rounding = identities.pop()
    return {
        "method": method,
        "seeds": seeds,
        "sampler": sampler,
        **({} if sampler == "native_circuit" else {"score_transform": transform}),
        "behavioral_protocol": protocol,
        "score_semantics": semantics,
        "structural_budget_unit": budget,
        "structural_rounding": rounding,
        "evaluation_settings_by_case": settings_by_case,
        "producer_by_case_seed": producers,
        **(
            {"selected_setting_index_by_case_seed": selected_settings}
            if selected_settings
            else {}
        ),
        "metrics": {
            name: replicate_statistics(
                {case: [rows[case, seed][name] for seed in seeds] for case in cases}
            )
            for name in sorted(next(iter(rows.values())))
        },
    }


def summarize(root: Path, cases: list[str], seeds: list[int]) -> dict:
    """Read CASE/sSEED/evaluation.json for each case and seed and summarize the records."""
    records = []
    for case in cases:
        for seed in seeds:
            path = root / case / f"s{seed}" / "evaluation.json"
            record = json.loads(path.read_text())
            if str(record["case_id"]) != case or record["seed"] != seed:
                raise ValueError(
                    f"Case or seed of the evaluation does not match its path: {path}."
                )
            records.append(record)
    return summarize_records(records, method=root.name, cases=cases, seeds=seeds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec, _ = structural_split_paths("split_b")
    cases = json.loads(spec.read_text())["held_out_case_ids"]
    result = summarize(args.results_root, cases, args.seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
