#!/usr/bin/env python3
"""Run the baseline methods on the held-out InterpBench cases."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

from mi.evaluation import interpbench_baseline_production as baseline_production
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    check_structural_split_name,
    select_structural_split,
    split_run_id,
    structural_split_paths,
)

RESULT_SCHEMA_VERSION = 1
RESULT_FILENAME = "result.json"
SETTING_RESULT_SCHEMA_VERSION = 1
SETTING_RESULT_FILENAME = "setting-result.json"
SETTING_RUN_ID_PREFIX = "baseline-setting"
PUBLISHED_SEED = baseline_production.OFFICIAL_RELEASE_BASELINE_SETTINGS.seed
METHOD_IDS = baseline_production.OFFICIAL_METHOD_IDS
SCORE_METHOD_IDS = ("eap", "eap_ig")
SWEPT_METHOD_IDS = tuple(
    method_id for method_id in METHOD_IDS if method_id not in SCORE_METHOD_IDS
)
SCORE_OUTPUT_KIND = baseline_production.SCORE_VECTOR_OUTPUT_KIND
CIRCUIT_OUTPUT_KIND = baseline_production.THRESHOLDED_CIRCUIT_OUTPUT_KIND
SWEPT_OUTPUT_KIND = "native_circuit_sweep"
PUBLISHED_SWEEP_VALUES = (
    0.0,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    0.025,
    0.05,
    0.1,
    0.2,
    0.5,
    0.8,
    1.0,
    10.0,
    20.0,
    50.0,
    100.0,
)
KEPT_ARTIFACT_SUFFIXES = (".json", ".pt")


class BaselineCampaignError(RuntimeError):
    """Raised when a baseline run or its result is invalid."""


def held_out_case_ids(split_name: str) -> tuple[str, ...]:
    """Return the held-out cases of one split from its record file."""
    _spec_path, record_path = structural_split_paths(split_name)
    try:
        payload = json.loads(record_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BaselineCampaignError(
            f"Split {split_name!r} has no record at {record_path}."
        ) from exc
    case_ids = payload.get("test_case_ids") if isinstance(payload, Mapping) else None
    if not isinstance(case_ids, list) or not case_ids:
        raise BaselineCampaignError(
            f"The split record {record_path} lists no held-out cases."
        )
    return tuple(str(case_id) for case_id in case_ids)


def resolve_case_ids(split_name: str, requested: str) -> tuple[str, ...]:
    """Return the comma-separated held-out cases in ``requested``, or all held-out cases if it is empty."""
    held_out = held_out_case_ids(split_name)
    if not str(requested).strip():
        return held_out
    case_ids = tuple(part.strip() for part in str(requested).split(",") if part.strip())
    unknown = sorted(set(case_ids) - set(held_out))
    if not case_ids or len(set(case_ids)) != len(case_ids) or unknown:
        raise BaselineCampaignError(
            f"--cases must list distinct held-out cases of split {split_name!r}. Unknown cases: {unknown}."
        )
    return case_ids


def setting_run_id(
    method_id: str,
    case_id: str,
    seed: int,
    setting_index: int,
    split_name: str = DEFAULT_STRUCTURAL_SPLIT_NAME,
) -> str:
    """Return the run ID of ACDC or Subnetwork Probing at one sweep value."""
    return split_run_id(
        f"{SETTING_RUN_ID_PREFIX}-{method_id}-{case_id}-s{int(seed)}-r{int(setting_index):02d}",
        split_name,
    )


def published_cell_settings(method_id: str, seed: int) -> dict[str, object]:
    """Return the settings of a method in the InterpBench release with the given seed."""
    if method_id not in METHOD_IDS:
        raise BaselineCampaignError(f"Unknown baseline method {method_id!r}.")
    return baseline_production.official_baseline_settings(method_id, seed=seed)


def sweep_parameter(method_id: str) -> str:
    """Return the name of the hyperparameter that a method sweeps."""
    if method_id == "acdc":
        return "threshold"
    if method_id in {"subnetwork_probing_nodewise", "subnetwork_probing_edgewise"}:
        return "sp_regularization"
    raise BaselineCampaignError(f"Method {method_id!r} has no sweep.")


def swept_cell_settings(method_id: str, seed: int) -> dict[str, object]:
    """Return the settings recorded for the 16 runs of a sweep."""
    settings = published_cell_settings(method_id, seed)
    parameter = sweep_parameter(method_id)
    settings[parameter] = None
    settings["sweep_parameter"] = parameter
    settings["sweep_values"] = list(PUBLISHED_SWEEP_VALUES)
    return settings


def _settings_at_sweep_value(
    settings: Mapping[str, object], *, parameter: str, value: float
) -> dict[str, object]:
    resolved = {
        key: item
        for key, item in settings.items()
        if key not in {"sweep_parameter", "sweep_values"}
    }
    resolved[parameter] = float(value)
    return resolved


def cell_result_dir(
    result_root: Path, *, method_id: str, case_id: str, seed: int
) -> Path:
    """Return the result directory of one method, case, and seed."""
    return Path(result_root) / str(method_id) / str(case_id) / f"s{int(seed)}"


def _run_sweep_setting(
    *,
    case_id: str,
    method_id: str,
    seed: int,
    setting_index: int,
    output_dir: Path,
    shared_settings: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Run ACDC or Subnetwork Probing at one sweep value."""
    if method_id not in SWEPT_METHOD_IDS:
        raise BaselineCampaignError(f"Method {method_id!r} has no sweep.")
    if not 0 <= int(setting_index) < len(PUBLISHED_SWEEP_VALUES):
        raise BaselineCampaignError(
            f"Setting index {setting_index} is outside the sweep."
        )
    setting = float(PUBLISHED_SWEEP_VALUES[int(setting_index)])
    shared_settings = (
        swept_cell_settings(method_id, seed)
        if shared_settings is None
        else dict(shared_settings)
    )
    run_settings = _settings_at_sweep_value(
        shared_settings,
        parameter=sweep_parameter(method_id),
        value=setting,
    )
    run = baseline_production.run_official_baseline_cell(
        case_id=str(case_id),
        method_id=method_id,
        settings=run_settings,
        output_dir=output_dir,
    )
    if run.get("method_output_kind") != CIRCUIT_OUTPUT_KIND:
        raise BaselineCampaignError(
            f"Method {method_id!r} at sweep value {setting} did not return a circuit."
        )
    official_evaluation = run.get("official_evaluation")
    if not isinstance(official_evaluation, Mapping):
        raise BaselineCampaignError(
            f"Method {method_id!r} at sweep value {setting} returned no evaluation."
        )
    sampling = run.get("sampling")
    if not isinstance(sampling, Mapping):
        raise BaselineCampaignError(
            f"Method {method_id!r} at sweep value {setting} returned no sampling settings."
        )
    return {
        "setting_index": int(setting_index),
        "setting": setting,
        "settings": run_settings,
        "runtime_seconds": float(run["runtime_seconds"]),
        "sampling": dict(sampling),
        "official_evaluation": dict(official_evaluation),
    }


def _assemble_swept_cell(
    method_id: str,
    setting_runs: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Combine the runs at all sweep values into one sweep result."""
    if method_id not in SWEPT_METHOD_IDS:
        raise BaselineCampaignError(f"Method {method_id!r} has no sweep.")
    by_index: dict[int, Mapping[str, object]] = {}
    for run in setting_runs:
        index = int(run["setting_index"])
        if index in by_index:
            raise BaselineCampaignError(f"Setting index {index} is duplicated.")
        by_index[index] = run
    expected_indices = set(range(len(PUBLISHED_SWEEP_VALUES)))
    missing = sorted(expected_indices - set(by_index))
    unexpected = sorted(set(by_index) - expected_indices)
    if missing or unexpected:
        raise BaselineCampaignError(
            f"Sweep values are incomplete: missing {missing}, unexpected {unexpected}."
        )
    runs: list[dict[str, object]] = []
    runtime_seconds = 0.0
    sampling_payloads: list[dict[str, object]] = []
    for index, expected_setting in enumerate(PUBLISHED_SWEEP_VALUES):
        run = by_index[index]
        setting = float(run["setting"])
        if setting != float(expected_setting):
            raise BaselineCampaignError(
                f"Setting index {index} has value {setting}, expected {expected_setting}."
            )
        official_evaluation = run.get("official_evaluation")
        if not isinstance(official_evaluation, Mapping):
            raise BaselineCampaignError(f"Setting index {index} has no evaluation.")
        setting_runtime = float(run["runtime_seconds"])
        runtime_seconds += setting_runtime
        sampling = run.get("sampling")
        if not isinstance(sampling, Mapping):
            raise BaselineCampaignError(
                f"Setting index {index} has no sampling settings."
            )
        sampling_payloads.append(dict(sampling))
        retained = {
            "setting_index": index,
            "setting": setting,
            "runtime_seconds": setting_runtime,
            "official_evaluation": dict(official_evaluation),
        }
        if run.get("source_run_id") is not None:
            retained["source_run_id"] = str(run["source_run_id"])
        runs.append(retained)
    sampling_identities = {
        json.dumps(payload, sort_keys=True, separators=(",", ":"))
        for payload in sampling_payloads
    }
    if len(sampling_identities) != 1:
        raise BaselineCampaignError(
            "The runs of the sweep used different sampling settings."
        )
    return {
        "method_output_kind": SWEPT_OUTPUT_KIND,
        "runtime_seconds": runtime_seconds,
        "sampling": sampling_payloads[0],
        "official_evaluation": {
            "sweep_parameter": sweep_parameter(method_id),
            "sweep_values": list(PUBLISHED_SWEEP_VALUES),
            "runs": runs,
        },
    }


def _write_complete_cell_result(
    *,
    split_name: str,
    method_id: str,
    case_id: str,
    seed: int,
    settings: Mapping[str, object],
    cell: Mapping[str, object],
    destination: Path,
    source_setting_run_ids: Sequence[str] = (),
) -> dict[str, object]:
    from mi.file_io import atomic_write_json

    destination.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "split_name": split_name,
        "method_id": method_id,
        "case_id": str(case_id),
        "seed": int(seed),
        "settings": dict(settings),
        "method_output_kind": str(cell["method_output_kind"]),
        "runtime_seconds": float(cell["runtime_seconds"]),
    }
    if cell["method_output_kind"] == SCORE_OUTPUT_KIND:
        result["score_relative_path"] = "artifacts/scores.json"
    else:
        result["official_evaluation"] = cell["official_evaluation"]
    sampling = cell.get("sampling")
    if isinstance(sampling, Mapping):
        result["sampling"] = dict(sampling)
    if source_setting_run_ids:
        result["source_setting_run_ids"] = list(source_setting_run_ids)
    atomic_write_json(destination / RESULT_FILENAME, result)
    return result


def run_cell(
    *,
    split_name: str,
    method_id: str,
    case_id: str,
    seed: int,
    runner_seed: int | None = None,
    clean_data_seed: int | None = None,
    corrupted_data_seed: int | None = None,
) -> dict[str, object]:
    """Run one baseline method on one case and seed, and write its result.

    EAP and EAP-IG write signed edge scores.
    ACDC and Subnetwork Probing write the result of the run at each sweep value.
    """
    from mi.data.interpbench_program_analysis import (
        load_structural_program_split_record,
    )
    from mi.utils.paths import get_output_dir, get_result_dir

    resolved_split = select_structural_split(split_name)
    if method_id not in METHOD_IDS:
        raise BaselineCampaignError(f"Unknown baseline method {method_id!r}.")
    record = load_structural_program_split_record()
    if str(case_id) not in set(record.test_case_ids):
        raise BaselineCampaignError(
            f"Case {case_id!r} is not held out on split {resolved_split!r}."
        )
    resolved_runner_seed = int(seed if runner_seed is None else runner_seed)
    settings = (
        published_cell_settings(method_id, resolved_runner_seed)
        if method_id in SCORE_METHOD_IDS
        else swept_cell_settings(method_id, resolved_runner_seed)
    )
    if (clean_data_seed is None) != (corrupted_data_seed is None):
        raise BaselineCampaignError(
            "Clean and corrupted data seeds must be provided together."
        )
    if clean_data_seed is not None:
        if method_id != "acdc":
            raise BaselineCampaignError(
                "Explicit clean and corrupted data seeds are supported only for ACDC."
            )
        settings.update(
            {
                "data_replicate": int(seed),
                "clean_data_seed": int(clean_data_seed),
                "corrupted_data_seed": int(corrupted_data_seed),
            }
        )
    output_dir = (
        get_output_dir() / "baselines" / method_id / str(case_id) / f"s{int(seed)}"
    )
    if method_id in SCORE_METHOD_IDS:
        cell = baseline_production.run_official_baseline_cell(
            case_id=str(case_id),
            method_id=method_id,
            settings=settings,
            output_dir=output_dir,
        )
    else:
        setting_runs = [
            _run_sweep_setting(
                case_id=str(case_id),
                method_id=method_id,
                seed=seed,
                setting_index=setting_index,
                output_dir=output_dir / f"setting-{setting_index:02d}",
                shared_settings=settings,
            )
            for setting_index in range(len(PUBLISHED_SWEEP_VALUES))
        ]
        cell = _assemble_swept_cell(method_id, setting_runs)
    destination = cell_result_dir(
        get_result_dir(), method_id=method_id, case_id=case_id, seed=seed
    )
    # Copy the circuits and score files to the result directory for evaluation.
    for path in sorted(
        p for p in output_dir.rglob("*") if p.suffix in KEPT_ARTIFACT_SUFFIXES
    ):
        target = destination / "artifacts" / path.relative_to(output_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    return _write_complete_cell_result(
        split_name=resolved_split,
        method_id=method_id,
        case_id=case_id,
        seed=seed,
        settings=settings,
        cell=cell,
        destination=destination,
    )


def run_setting(
    *,
    split_name: str,
    method_id: str,
    case_id: str,
    seed: int,
    setting_index: int,
) -> dict[str, object]:
    """Run ACDC or Subnetwork Probing at one sweep value and write its result."""
    from mi.data.interpbench_program_analysis import (
        load_structural_program_split_record,
    )
    from mi.file_io import atomic_write_json
    from mi.utils.paths import get_output_dir, get_result_dir

    resolved_split = select_structural_split(split_name)
    if method_id not in SWEPT_METHOD_IDS:
        raise BaselineCampaignError(f"Method {method_id!r} has no sweep.")
    record = load_structural_program_split_record()
    if str(case_id) not in set(record.test_case_ids):
        raise BaselineCampaignError(
            f"Case {case_id!r} is not held out on split {resolved_split!r}."
        )
    output_dir = (
        get_output_dir()
        / "baselines"
        / method_id
        / str(case_id)
        / f"s{int(seed)}"
        / f"setting-{int(setting_index):02d}"
    )
    setting = _run_sweep_setting(
        case_id=str(case_id),
        method_id=method_id,
        seed=seed,
        setting_index=setting_index,
        output_dir=output_dir,
    )
    result = {
        "schema_version": SETTING_RESULT_SCHEMA_VERSION,
        "split_name": resolved_split,
        "method_id": method_id,
        "case_id": str(case_id),
        "seed": int(seed),
        "source_run_id": setting_run_id(
            method_id, case_id, seed, setting_index, resolved_split
        ),
        **setting,
    }
    destination = get_result_dir()
    for path in sorted(
        path for path in output_dir.rglob("*") if path.suffix in KEPT_ARTIFACT_SUFFIXES
    ):
        target = destination / "artifacts" / path.relative_to(output_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    atomic_write_json(destination / SETTING_RESULT_FILENAME, result)
    return result


def load_setting_results(
    results_root: str | Path,
) -> list[tuple[Path, dict[str, object]]]:
    """Load every sweep value result below ``results_root``."""
    root = Path(results_root).expanduser().resolve()
    if not root.is_dir():
        raise BaselineCampaignError(f"No sweep value results directory at {root}.")
    results: list[tuple[Path, dict[str, object]]] = []
    for path in sorted(root.rglob(SETTING_RESULT_FILENAME)):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, Mapping)
            or payload.get("schema_version") != SETTING_RESULT_SCHEMA_VERSION
        ):
            raise BaselineCampaignError(f"Unsupported sweep value result at {path}.")
        required = {
            "split_name",
            "method_id",
            "case_id",
            "seed",
            "source_run_id",
            "setting_index",
            "setting",
            "settings",
            "runtime_seconds",
            "official_evaluation",
        }
        missing = sorted(required - set(payload))
        if missing:
            raise BaselineCampaignError(
                f"Sweep value result at {path} is missing fields {missing}."
            )
        results.append((path, dict(payload)))
    if not results:
        raise BaselineCampaignError(f"No sweep value results found below {root}.")
    return results


def merge_setting_results(
    *,
    split_name: str,
    method_id: str,
    case_id: str,
    seed: int,
    results_root: str | Path,
) -> dict[str, object]:
    """Merge the sweep value results of one method, case, and seed, and write the merged result."""
    from mi.data.interpbench_program_analysis import (
        load_structural_program_split_record,
    )
    from mi.utils.paths import get_result_dir

    resolved_split = select_structural_split(split_name)
    if method_id not in SWEPT_METHOD_IDS:
        raise BaselineCampaignError(f"Method {method_id!r} has no sweep.")
    record = load_structural_program_split_record()
    if str(case_id) not in set(record.test_case_ids):
        raise BaselineCampaignError(
            f"Case {case_id!r} is not held out on split {resolved_split!r}."
        )
    loaded = load_setting_results(results_root)
    expected_identity = (resolved_split, method_id, str(case_id), int(seed))
    for path, payload in loaded:
        identity = (
            str(payload["split_name"]),
            str(payload["method_id"]),
            str(payload["case_id"]),
            int(payload["seed"]),
        )
        if identity != expected_identity:
            raise BaselineCampaignError(
                f"Sweep value result at {path} belongs to {identity}, expected {expected_identity}."
            )
    setting_runs = [payload for _path, payload in loaded]
    cell = _assemble_swept_cell(method_id, setting_runs)
    destination = cell_result_dir(
        get_result_dir(), method_id=method_id, case_id=case_id, seed=seed
    )
    for path, payload in loaded:
        source = path.parent / "artifacts"
        if not source.is_dir():
            continue
        setting_index = int(payload["setting_index"])
        for artifact in sorted(
            candidate for candidate in source.rglob("*") if candidate.is_file()
        ):
            target = (
                destination
                / "artifacts"
                / f"setting-{setting_index:02d}"
                / artifact.relative_to(source)
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(artifact, target)
    source_run_ids = [
        str(run["source_run_id"])
        for run in sorted(setting_runs, key=lambda item: int(item["setting_index"]))
    ]
    return _write_complete_cell_result(
        split_name=resolved_split,
        method_id=method_id,
        case_id=case_id,
        seed=seed,
        settings=swept_cell_settings(method_id, seed),
        cell=cell,
        destination=destination,
        source_setting_run_ids=source_run_ids,
    )


def _run(args: argparse.Namespace) -> int:
    result = run_cell(
        split_name=args.split,
        method_id=args.method,
        case_id=args.case_id,
        seed=int(args.seed),
        runner_seed=args.runner_seed,
        clean_data_seed=args.clean_data_seed,
        corrupted_data_seed=args.corrupted_data_seed,
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "method_id": result["method_id"],
                "case_id": result["case_id"],
                "seed": result["seed"],
                "method_output_kind": result["method_output_kind"],
            },
            sort_keys=True,
        )
    )
    return 0


def _run_setting(args: argparse.Namespace) -> int:
    result = run_setting(
        split_name=args.split,
        method_id=args.method,
        case_id=args.case_id,
        seed=int(args.seed),
        setting_index=int(args.setting_index),
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "method_id": result["method_id"],
                "case_id": result["case_id"],
                "seed": result["seed"],
                "setting_index": result["setting_index"],
                "setting": result["setting"],
            },
            sort_keys=True,
        )
    )
    return 0


def _merge_settings(args: argparse.Namespace) -> int:
    from mi.utils.paths import get_data_dir

    result = merge_setting_results(
        split_name=args.split,
        method_id=args.method,
        case_id=args.case_id,
        seed=int(args.seed),
        results_root=Path(args.results_root) if args.results_root else get_data_dir(),
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "method_id": result["method_id"],
                "case_id": result["case_id"],
                "seed": result["seed"],
                "method_output_kind": result["method_output_kind"],
                "source_setting_run_ids": result["source_setting_run_ids"],
            },
            sort_keys=True,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_split(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--split",
            default=DEFAULT_STRUCTURAL_SPLIT_NAME,
            type=check_structural_split_name,
            help="Name of the evaluation split (default split_b).",
        )

    run = sub.add_parser("run", help="Run one baseline method on one held-out case.")
    add_split(run)
    run.add_argument("--method", choices=METHOD_IDS, required=True)
    run.add_argument("--case-id", required=True)
    run.add_argument("--seed", type=int, default=PUBLISHED_SEED)
    run.add_argument("--runner-seed", type=int)
    run.add_argument("--clean-data-seed", type=int)
    run.add_argument("--corrupted-data-seed", type=int)
    run.set_defaults(handler=_run)

    run_setting_parser = sub.add_parser(
        "run-setting",
        help="Run ACDC or Subnetwork Probing at one sweep value for one case and seed.",
    )
    add_split(run_setting_parser)
    run_setting_parser.add_argument("--method", choices=SWEPT_METHOD_IDS, required=True)
    run_setting_parser.add_argument("--case-id", required=True)
    run_setting_parser.add_argument("--seed", type=int, default=PUBLISHED_SEED)
    run_setting_parser.add_argument("--setting-index", type=int, required=True)
    run_setting_parser.set_defaults(handler=_run_setting)

    merge_parser = sub.add_parser(
        "merge-settings", help="Merge the sweep value results for one case and seed."
    )
    add_split(merge_parser)
    merge_parser.add_argument("--method", choices=SWEPT_METHOD_IDS, required=True)
    merge_parser.add_argument("--case-id", required=True)
    merge_parser.add_argument("--seed", type=int, default=PUBLISHED_SEED)
    merge_parser.add_argument(
        "--results-root",
        default="",
        help="Directory that holds the sweep value results (default MI_DATA_ROOT).",
    )
    merge_parser.set_defaults(handler=_merge_settings)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
