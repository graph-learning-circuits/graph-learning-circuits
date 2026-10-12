"""Write LaTeX table rows and figure data from result summaries.

With ``--summaries``, the script first selects raw or absolute scores and top-k or
backward greedy sampling for each method except ACDC on validation data.
"""

import argparse
import csv
import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from mi.evaluation.official_mib_api import MIB_OFFICIAL_PERCENTAGES
from scripts.summarize_evaluations import SCORE_TRANSFORMS, select_validation_pipeline

STATISTICS = ("mean", "median", "q1", "q3", "min", "max")
PRECISION_RECALL_LEVELS = (
    *(f"{fraction:g}" for fraction in MIB_OFFICIAL_PERCENTAGES),
    "ground_truth_size",
)
BASELINE_REPLICATE_SEEDS = (0, 1, 2, 3, 4)


def _expected_score_semantics(method: str) -> str:
    if method.startswith("subnetwork_probing_"):
        return "native_gate_logit"
    if method in ("eap", "eap_ig"):
        return "signed_attribution"
    return "keep_logit"


def _validation_contract(method: str, split: dict, study: dict) -> tuple:
    from mi.evaluation.interpbench_baseline_production import (
        OFFICIAL_RELEASE_BASELINE_SETTINGS,
    )
    from mi.importance.pg_explainer.study import PG_FINAL_SEEDS, PG_HPO_SEED, PG_METHOD

    development = tuple(map(str, split["trainval_case_ids"]))
    heldout = tuple(map(str, split["test_case_ids"]))
    if (
        len(set(development)) != 25
        or len(set(heldout)) != 16
        or set(development) & set(heldout)
    ):
        raise ValueError(
            "The evaluation split must have 25 cross-validation cases and 16 held-out cases."
        )
    if method in {arm["name"] for arm in study["arms"]} or method == PG_METHOD:
        groups = {
            case: str(split["case_to_leakage_group"][case]) for case in development
        }
        sizes = Counter(groups.values())
        weights = {case: 1 / sizes[groups[case]] for case in development}
        validation_seeds = (
            study["protocol"]["hpo_seeds"] if method != PG_METHOD else (PG_HPO_SEED,)
        )
        test_seeds = (
            study["protocol"]["post_hpo_seeds"]
            if method != PG_METHOD
            else PG_FINAL_SEEDS
        )
        return "auroc", development, validation_seeds, weights, test_seeds
    if method in ("eap", "eap_ig"):
        seed = OFFICIAL_RELEASE_BASELINE_SETTINGS.seed
        return "cmd_minus_cpr", heldout, (seed,), None, (seed,)
    if method in ("subnetwork_probing_edgewise", "subnetwork_probing_nodewise"):
        return (
            "cmd_minus_cpr",
            heldout,
            BASELINE_REPLICATE_SEEDS,
            None,
            BASELINE_REPLICATE_SEEDS,
        )
    raise ValueError(f"Unsupported method for validation selection: {method}.")


def _test_summary_pairs(summaries: list[dict], test_cases: set[str]) -> dict:
    by_method = {}
    for summary in summaries:
        if summary.get("evaluation_split", "test") != "test":
            raise ValueError("Only test summaries may be exported after selection.")
        if set(map(str, summary["evaluation_settings_by_case"])) != test_cases:
            raise ValueError("Test summaries must cover the 16 held-out cases.")
        method = summary["method"]
        if method == "acdc":
            if "score_transform" in summary:
                raise ValueError("ACDC summaries must not have a score_transform.")
            transform = None
        else:
            transform = summary.get("score_transform")
            if transform not in SCORE_TRANSFORMS:
                raise ValueError(
                    f"Expected score_transform 'identity' or 'absolute', got {transform!r}."
                )
        pair = by_method.setdefault((method, transform), {})
        if summary["sampler"] in pair:
            raise ValueError(
                "Duplicate summary for a method with the same scores and sampling method."
            )
        pair[summary["sampler"]] = summary
    if not by_method:
        raise ValueError("Supply result summaries for validation selection.")
    return by_method


def _declared_selection(summaries: list[dict]) -> tuple[dict, dict, dict]:
    from mi.utils.paths import get_repo_root
    from mi.utils.structural_splits import structural_split_paths

    _, split_path = structural_split_paths("split_b")
    split = json.loads(split_path.read_text())
    study = json.loads((get_repo_root() / "config" / "studies.json").read_text())
    by_method = _test_summary_pairs(summaries, set(map(str, split["test_case_ids"])))
    return split, study, by_method


def _sp_selected_objective(record: dict) -> float:
    from scripts.run_baselines import PUBLISHED_SWEEP_VALUES

    if record.get("criterion") != (
        "validation CMD minus CPR over one complete score curve"
    ):
        raise ValueError(
            "Subnetwork Probing selection has a different validation criterion."
        )
    candidates = record["validation"]
    if (
        len(candidates) != len(PUBLISHED_SWEEP_VALUES)
        or {row["setting_index"] for row in candidates}
        != set(range(len(PUBLISHED_SWEEP_VALUES)))
        or any(type(row["setting_index"]) is not int for row in candidates)
    ):
        raise ValueError(
            "Subnetwork Probing selection needs validation results for all 16 sweep values."
        )
    for row in candidates:
        if (
            row["curve"].get("score_export") != "native_logit"
            or row["curve"].get("score_transform") != record["score_transform"]
            or row["curve"].get("subgraph_selection") != record["sampler"]
        ):
            raise ValueError(
                "Subnetwork Probing validation curve uses different score settings than its selection."
            )
        if (
            row["regularization_coefficient"]
            != PUBLISHED_SWEEP_VALUES[row["setting_index"]]
        ):
            raise ValueError(
                "Subnetwork Probing validation regularization strength differs from the sweep."
            )
        objective = row["curve"]["cmd"] - row["curve"]["cpr"]
        if not math.isfinite(objective) or row["objective"] != objective:
            raise ValueError(
                "Subnetwork Probing validation objective differs from its saved curve."
            )
    chosen = min(candidates, key=lambda row: (row["objective"], row["setting_index"]))
    if record["selected_setting_index"] != chosen["setting_index"]:
        raise ValueError(
            "The selected Subnetwork Probing sweep value is not the validation minimum. Ties go to the lowest index."
        )
    return chosen["objective"]


def _validation_value(record: dict, is_sp: bool, path: Path) -> float:
    if is_sp:
        return _sp_selected_objective(record)
    if record.get("evaluation_split") != "validation":
        raise ValueError(f"Evaluation is not on validation data: {path}.")
    return record["behavioral_curve"]["cmd"] - record["behavioral_curve"]["cpr"]


def validation_observations(root: Path, summaries: list[dict]) -> list[dict]:
    """Return validation observations from a JSON list file or from the baseline validation records in a directory."""
    if root.is_file():
        observations = json.loads(root.read_text())
        if not isinstance(observations, list):
            raise ValueError("Validation observations must be a flat list.")
        return observations
    if not root.is_dir():
        raise ValueError(f"Validation records directory is missing: {root}.")
    split, study, by_method = _declared_selection(summaries)
    observations = []
    for method, transform in by_method:
        if method == "acdc":
            continue
        criterion, cases, seeds, _, _ = _validation_contract(method, split, study)
        if criterion == "auroc":
            continue
        is_sp = method.startswith("subnetwork_probing_")
        for sampler in ("top_k", "greedy"):
            for case in cases:
                for seed in seeds:
                    path = (
                        root
                        / transform
                        / sampler
                        / method
                        / case
                        / f"s{seed}"
                        / ("selection.json" if is_sp else "evaluation.json")
                    )
                    record = json.loads(path.read_text())
                    identity = (
                        record["method_id"],
                        str(record["case_id"]),
                        record["seed"],
                        record["sampler"],
                        record.get("score_transform"),
                    )
                    if identity != (method, case, seed, sampler, transform):
                        raise ValueError(
                            f"Validation record fields do not match its path {path}."
                        )
                    if not is_sp and record.get(
                        "score_semantics"
                    ) != _expected_score_semantics(method):
                        raise ValueError(
                            f"Validation score semantics differ from {path}."
                        )
                    observations.append(
                        {
                            "method_id": method,
                            "score_transform": transform,
                            "case_id": case,
                            "seed": seed,
                            "sampler": sampler,
                            "evaluation_split": "validation",
                            "criterion": criterion,
                            "score_semantics": _expected_score_semantics(method),
                            "value": _validation_value(record, is_sp, path),
                            **(
                                {
                                    "selected_setting_index": record[
                                        "selected_setting_index"
                                    ]
                                }
                                if is_sp
                                else {"producer": record.get("producer")}
                            ),
                        }
                    )
    return observations


def _summary_case_seed_identity(summary: dict, field: str, test_seeds: tuple) -> dict:
    identity = summary.get(field)
    if (
        not isinstance(identity, dict)
        or set(identity) != set(summary["evaluation_settings_by_case"])
        or any(
            set(replicates) != {str(seed) for seed in test_seeds}
            or any(value is None for value in replicates.values())
            for replicates in identity.values()
        )
    ):
        raise ValueError(f"Test {field} is incomplete for {summary['method']}.")
    return identity


def _scored_pair_metadata(
    method: str, pair: dict, test_seeds: tuple, previous: dict | None
) -> dict:
    if set(pair) != {"top_k", "greedy"}:
        raise ValueError(
            f"Test summaries for both sampling methods are required for {method}."
        )
    metadata = {
        key: pair["top_k"][key]
        for key in (
            "seeds",
            "score_semantics",
            "behavioral_protocol",
            "structural_budget_unit",
            "structural_rounding",
            "evaluation_settings_by_case",
        )
    }
    identity_field = (
        "selected_setting_index_by_case_seed"
        if method.startswith("subnetwork_probing_")
        else "producer_by_case_seed"
    )
    for summary in pair.values():
        _summary_case_seed_identity(summary, identity_field, test_seeds)
    if identity_field == "producer_by_case_seed":
        metadata[identity_field] = pair["top_k"][identity_field]
    if any(pair["greedy"][key] != value for key, value in metadata.items()) or (
        previous is not None and previous != metadata
    ):
        raise ValueError(f"Test summaries are incompatible for {method}.")
    if metadata["score_semantics"] != _expected_score_semantics(method):
        raise ValueError(f"Score semantics differ from the study for {method}.")
    if any(tuple(summary["seeds"]) != tuple(test_seeds) for summary in pair.values()):
        raise ValueError(f"Test seeds differ from the study for {method}.")
    return metadata


def _validate_validation_producers(observations: list[dict]) -> None:
    producers = {}
    for row in observations:
        key = row["case_id"], row["seed"]
        producer = row.get("producer")
        if producer is None or (key in producers and producers[key] != producer):
            raise ValueError(
                "Validation scores come from different runs for different scores or sampling methods."
            )
        producers[key] = producer


def _validate_sp_settings(pair: dict, observations: list[dict]) -> None:
    for row in observations:
        index = pair[row["sampler"]]["selected_setting_index_by_case_seed"][
            row["case_id"]
        ][str(row["seed"])]
        if index != row["selected_setting_index"]:
            raise ValueError(
                "Subnetwork Probing test setting differs from its validation selection."
            )


def select_summaries(
    summaries: list[dict], observations: list[dict]
) -> tuple[list[dict], dict]:
    """Select one test summary per method from validation observations.

    Returns the selected summaries and the selection record of each method.
    """
    split, study, by_method = _declared_selection(summaries)
    if not isinstance(observations, list):
        raise ValueError("Validation observations must be a list.")
    by_observation = {}
    for row in observations:
        if row.get("score_semantics") != _expected_score_semantics(row["method_id"]):
            raise ValueError("Validation score semantics differ from the study.")
        key = row["method_id"], row.get("score_transform")
        by_observation.setdefault(key, []).append(row)
    scored = set(by_method) - {("acdc", None)}
    if set(by_observation) != scored:
        raise ValueError(
            "Validation observations must cover exactly the methods and scores of the test summaries."
        )
    for method in {method for method, _ in scored}:
        if {transform for name, transform in scored if name == method} != set(
            SCORE_TRANSFORMS
        ):
            raise ValueError(f"Both raw and absolute scores are required for {method}.")
    selected, choices = [], {}
    for method in dict.fromkeys(method for method, _ in by_method):
        if method == "acdc":
            pair = by_method[method, None]
            if set(pair) != {"native_circuit"}:
                raise ValueError(
                    "ACDC requires one summary with sampler 'native_circuit'."
                )
            if tuple(pair["native_circuit"]["seeds"]) != BASELINE_REPLICATE_SEEDS:
                raise ValueError("ACDC test seeds differ from the study settings.")
            selected.append(pair["native_circuit"])
            continue
        criterion, cases, seeds, weights, test_seeds = _validation_contract(
            method, split, study
        )
        metadata = None
        method_observations = []
        for transform in SCORE_TRANSFORMS:
            pair = by_method[method, transform]
            metadata = _scored_pair_metadata(method, pair, test_seeds, metadata)
            if method.startswith("subnetwork_probing_"):
                _validate_sp_settings(pair, by_observation[method, transform])
            method_observations.extend(by_observation[method, transform])
        if not method.startswith("subnetwork_probing_"):
            _validate_validation_producers(method_observations)
        choice = select_validation_pipeline(
            method_observations,
            expected_case_seeds={case: seeds for case in cases},
            case_weights=weights,
        )
        if (
            method in {arm["name"] for arm in study["arms"]}
            or method == "target_local_pgexplainer"
        ):
            bindings = {
                (row["selected_score_transform"], row["selected_sampler"])
                for transform in SCORE_TRANSFORMS
                for row in by_method[method, transform].values()
            }
            if bindings != {(choice["score_transform"], choice["selected_sampler"])}:
                raise ValueError(
                    "The validation selection differs from the scores and sampling method that the hyperparameter search selected."
                )
        if choice["criterion"] != criterion:
            raise ValueError(
                f"Validation criterion differs from the study for {method}."
            )
        choices[method] = choice
        selected.append(
            by_method[method, choice["score_transform"]][choice["selected_sampler"]]
        )
    return selected, choices


def table_cell(value: float, sd: float | None) -> str:
    text = f"{value:.3f}"
    if sd is not None:
        text += rf" \pm {sd:.4f}"
    return f"${text}$"


def export(
    summaries: list[dict], output: Path, reported_methods: Sequence[dict] = ()
) -> None:
    """Write table rows and figure data from result summaries."""
    rows = []
    seen = set()
    for payload in summaries:
        for metric, values in payload["metrics"].items():
            if metric == "rectangular_auroc":
                continue
            transform = (
                "native"
                if payload["method"] == "acdc"
                else payload.get("score_transform")
            )
            if payload["method"] != "acdc" and transform not in SCORE_TRANSFORMS:
                raise ValueError(
                    f"Expected score_transform 'identity' or 'absolute', got {transform!r}."
                )
            key = payload["method"], transform, payload["sampler"], metric
            if key in seen:
                raise ValueError(f"Duplicate result summary: {key}.")
            seen.add(key)
            row = dict(zip(("method", "score_transform", "sampler", "metric"), key))
            row.update(
                {
                    name: payload[name]
                    for name in (
                        "score_semantics",
                        "behavioral_protocol",
                        "structural_budget_unit",
                        "structural_rounding",
                    )
                }
            )
            row["seeds"] = json.dumps(payload["seeds"])
            row["cv_auroc"] = payload.get("cv_auroc")
            row.update({name: values[name] for name in STATISTICS})
            row.update(
                {
                    f"{name}_sd": values["seed_statistic_sample_sd"][name]
                    for name in STATISTICS
                }
            )
            row.update({name: values[name] for name in ("whisker_low", "whisker_high")})
            rows.append(row)
    if not rows:
        raise ValueError("No result summaries were supplied.")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "figure-data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_method = {summary["method"]: summary["metrics"] for summary in summaries}
    if not reported_methods:
        lines = []
        for row in rows:
            labels = [row[name].replace("_", r"\_") for name in ("method", "metric")]
            cells = [table_cell(row[name], row[f"{name}_sd"]) for name in STATISTICS]
            lines.append(" & ".join(labels + cells) + r" \\")
        (output / "table-rows.tex").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        return
    present = by_method[reported_methods[0]["configuration_id"]]
    for filename, metrics, statistics, sd in (
        ("heldout-rows.tex", ("trapezoidal_auroc",), STATISTICS, True),
        ("secondary-rows.tex", ("average_precision", "cmd", "cpr"), ("mean",), True),
        *(
            (
                f"{measure}-rows.tex",
                [
                    f"{measure}_at_{level}"
                    for level in PRECISION_RECALL_LEVELS
                    if f"{measure}_at_{level}" in present
                ],
                ("median",),
                False,
            )
            for measure in ("precision", "recall")
        ),
    ):
        lines = []
        for method in reported_methods:
            values = by_method[method["configuration_id"]]
            cells = [
                table_cell(
                    values[metric][statistic],
                    values[metric]["seed_statistic_sample_sd"][statistic]
                    if sd
                    else None,
                )
                for metric in metrics
                for statistic in statistics
            ]
            lines.append(" & ".join([method["label"], *cells]) + r" \\")
        (output / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--results",
        type=Path,
        help="JSON file with the held-out summaries and the methods to report.",
    )
    inputs.add_argument("--summaries", type=Path, nargs="+")
    parser.add_argument("--validation", type=Path, nargs="+", metavar="PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.results:
        if args.validation:
            parser.error("--validation applies only to --summaries.")
        results = json.loads(args.results.read_text())
        export(results["summaries"], args.output, results["reported_methods"])
        return
    if not args.validation:
        parser.error("--summaries requires --validation.")
    summaries = []
    for path in args.summaries:
        payload = json.loads(path.read_text())
        summaries.extend(payload["summaries"] if "summaries" in payload else [payload])
    summaries, choices = select_summaries(
        summaries,
        [
            row
            for path in args.validation
            for row in validation_observations(path, summaries)
        ],
    )
    export(summaries, args.output)
    (args.output / "sampler-selections.json").write_text(
        json.dumps(choices, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
