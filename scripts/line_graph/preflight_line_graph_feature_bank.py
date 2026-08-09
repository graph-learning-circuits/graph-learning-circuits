"""Report which cases already have cached features and which are missing.

Run this before training or the hyperparameter search.
It reads the feature store and checks it: no features are computed and no inputs are staged.
Failures are listed in the JSON payload and exit nonzero.

Every selected case must also build valid empty-edge topology under both graph transformations, for the no-edge control.
With --check-edge-pruning-inputs, the Edge Pruning baseline's staged inputs are checked too: the mib-circuit-track scripts must be present, the in-scope task IDs must resolve to natively supported models, and each task's tokenizer and datasets must load from the local cache without loading model weights.
That probe runs with Hugging Face offline mode set, so a missing asset fails here rather than being downloaded mid-run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from mi.data.feature_bank import FeatureBankLayout, list_feature_bank_manifests
from mi.data.interpbench_program_analysis import default_staged_structural_case_bank_ids
from mi.importance.training.line_graph_experiment import (
    preflight_support_pool_contracts,
    select_case_stores,
)
from mi.data.line_graph_feature_bank import LineGraphSplit
from mi.data.mib import (
    list_mib_task_ids,
    list_quick_mib_task_ids,
    load_mib_task,
)
from mi.data.mib_protocol import MIB_CIRCUIT_DISCOVERY_BUDGET
from scripts.line_graph.line_graph_eval_utils import canonical_mib_task_ids
from scripts.line_graph.normalize_mib_edge_pruning_runtime import (
    default_native_edge_pruning_task_ids,
    validate_native_edge_pruning_task_ids,
    validate_native_mib_repo,
)

EDGE_PRUNING_PREFLIGHT_SURFACE = "Edge-Pruning staged-input preflight"
DEFAULT_EDGE_PRUNING_NATIVE_REPO = Path("submodules/mib-circuit-track")
# Hugging Face offline switches enforced around the staged-input probe so a
# cache miss fails instead of triggering a download.
HF_OFFLINE_ENV_VARS = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")


@contextmanager
def _hf_offline_env() -> Iterator[None]:
    """Force Hugging Face offline mode for the enclosed staged-input probe.

    Sets every offline switch in :data:`HF_OFFLINE_ENV_VARS` to ``"1"`` and
    restores the previous values (including absence) afterward, so the probe
    can only pass on assets that are already staged in the local cache.
    """
    previous = {name: os.environ.get(name) for name in HF_OFFLINE_ENV_VARS}
    for name in HF_OFFLINE_ENV_VARS:
        os.environ[name] = "1"
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _parse_case_ids(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_splits(raw: str) -> tuple[LineGraphSplit, ...]:
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("Expected at least one split.")
    return tuple(LineGraphSplit(value) for value in values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--feature-bank-root",
        type=str,
        required=True,
        help="Root of the cached feature store to inspect.",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="interpbench",
        help="Benchmark whose cases to check.",
    )
    parser.add_argument(
        "--case-ids",
        type=str,
        default="",
        help="Comma-separated case IDs. Omit to check the whole staged bank.",
    )
    parser.add_argument(
        "--include-ioi",
        action="store_true",
        help="Include the IOI cases when --case-ids is omitted.",
    )
    parser.add_argument(
        "--require-curated-atb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require the curated ATB cases to be cached as well.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="train,val",
        help="Comma-separated splits to check.",
    )
    parser.add_argument(
        "--check-edge-pruning-inputs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also check that the Edge Pruning baseline's inputs are staged.",
    )
    parser.add_argument(
        "--edge-pruning-task-ids",
        type=str,
        default="",
        help="Comma-separated task IDs to check. Omit to use the supported quick set.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Path to write the JSON payload to. Omit to print it.",
    )
    return parser.parse_args()


def _resolve_edge_pruning_task_ids(raw_task_ids: str) -> list[str]:
    """Resolve the in-scope Edge Pruning task IDs.

    Mirrors the resolution the runtime script performs: an optional comma list,
    otherwise the supported quick MIB set, ordered and validated against the
    models Edge Pruning supports natively.
    """
    requested = _parse_case_ids(raw_task_ids) if raw_task_ids else None
    return validate_native_edge_pruning_task_ids(
        canonical_mib_task_ids(
            task_ids=(
                requested
                if requested
                else default_native_edge_pruning_task_ids(list_quick_mib_task_ids())
            ),
            benchmark_task_ids=list_mib_task_ids(),
            surface=EDGE_PRUNING_PREFLIGHT_SURFACE,
        ),
        surface=EDGE_PRUNING_PREFLIGHT_SURFACE,
    )


def _load_hf_tokenizer_without_weights(model_name: str):
    """Load a model's Hugging Face tokenizer without loading its weights.

    MIB tasks normally take their tokenizer from a fully loaded TransformerLens
    model. To probe loadability without paying for model weights, resolve the
    TransformerLens alias to its official Hugging Face name (for example
    ``gpt2-small`` to ``gpt2``) and load only the tokenizer. ``local_files_only``
    keeps the probe staged-only: a tokenizer missing from the local cache fails
    here rather than being downloaded.
    """
    from transformers import AutoTokenizer

    try:
        from transformer_lens.loading_from_pretrained import get_official_model_name

        resolved_name = get_official_model_name(model_name)
    except Exception:
        resolved_name = model_name
    return AutoTokenizer.from_pretrained(resolved_name, local_files_only=True)


def _probe_edge_pruning_task_inputs(task_id: str) -> None:
    """Materialize one task's tokenizer and Option-A datasets without weights.

    Edge Pruning's staged native inputs are the ``mib-circuit-track`` scripts
    (checked separately) plus the per-task tokenizer and dataset from the
    Hugging Face cache. This loads the task metadata without model weights,
    attaches the tokenizer weights-free when the loader leaves it unset, and
    builds the filtered train discovery budget and full filtered validation
    evaluation split through the canonical dataset builder.
    The whole probe runs in Hugging Face offline mode, so it can only pass on
    assets that were already staged; a cache miss fails the preflight instead
    of downloading. Skipping the model weights keeps the probe cheap while still
    confirming that the staged support data is present and loadable.
    """
    with _hf_offline_env():
        task = load_mib_task(task_id, load_model=False)
        if task.tokenizer is None:
            task.tokenizer = _load_hf_tokenizer_without_weights(task.hf_model_name)
        task.get_dataset(
            split="train",
            num_examples=MIB_CIRCUIT_DISCOVERY_BUDGET,
        )
        task.get_dataset(split="validation", num_examples=None)


def _run_edge_pruning_input_guard(
    args: argparse.Namespace,
) -> tuple[list[str], str, str]:
    """Preflight the Edge-Pruning staged native inputs.

    Runs the cheap offline checks first (native repo scripts present, in-scope
    task IDs resolvable and natively supported); only when those pass does it
    probe each task's tokenizer, filtered train discovery data, and full
    filtered validation data for loadability. Returns
    the resolved task inventory, the native repo path checked, and a single
    error string that is empty when every check passes.
    """
    native_repo = DEFAULT_EDGE_PRUNING_NATIVE_REPO
    errors: list[str] = []
    resolved_task_ids: list[str] = []
    stage_c_ok = True
    try:
        resolved_task_ids = _resolve_edge_pruning_task_ids(args.edge_pruning_task_ids)
    except Exception as exc:
        stage_c_ok = False
        errors.append(f"Edge-Pruning task-id resolution failed: {exc}")
    try:
        validate_native_mib_repo(native_repo)
    except Exception as exc:
        stage_c_ok = False
        errors.append(
            "Edge-Pruning native repo missing: initialize submodules/mib-circuit-track. "
            f"{exc}"
        )
    if stage_c_ok:
        unloadable: list[str] = []
        for task_id in resolved_task_ids:
            try:
                _probe_edge_pruning_task_inputs(task_id)
            except Exception:
                unloadable.append(task_id)
        if unloadable:
            errors.append(
                "Edge-Pruning staged inputs missing/unloadable for tasks: "
                f"{unloadable}."
            )
    return resolved_task_ids, str(native_repo), " ".join(errors)


def _build_preflight_payload(args: argparse.Namespace) -> dict[str, object]:
    layout = FeatureBankLayout(Path(args.feature_bank_root))
    splits = _parse_splits(args.splits)
    manifests = list_feature_bank_manifests(layout, benchmark=args.benchmark)
    available_case_ids = [manifest.case_id for manifest in manifests]
    available_case_id_set = set(available_case_ids)
    stores = select_case_stores(
        layout,
        benchmark=args.benchmark,
        case_ids=(
            _parse_case_ids(args.case_ids)
            if args.case_ids
            else (
                [
                    case_id
                    for case_id in default_staged_structural_case_bank_ids(
                        include_ioi=args.include_ioi,
                    )
                    if case_id in available_case_id_set
                ]
                if args.benchmark == "interpbench"
                else list(available_case_ids)
            )
        ),
    )
    selected_case_ids = list(stores)
    expected_case_ids: list[str] = []
    missing_expected_case_ids: list[str] = []
    required_curated_atb_error = ""
    if args.benchmark == "interpbench" and not args.case_ids:
        expected_case_ids = default_staged_structural_case_bank_ids(
            include_ioi=args.include_ioi,
        )
        missing_expected_case_ids = [
            case_id for case_id in expected_case_ids if case_id not in available_case_id_set
        ]
        if args.require_curated_atb and missing_expected_case_ids:
            required_curated_atb_error = (
                "The maintained structural benchmark requires the staged train/CV pool "
                "plus the sealed InterpBench test bank. Missing cached case IDs: "
                + ",".join(missing_expected_case_ids)
            )

    graph_hash_present = 0
    bad_cases: list[dict[str, str]] = []
    for case_id, store in sorted(stores.items()):
        if store.manifest.graph.graph_hash:
            graph_hash_present += 1
        try:
            preflight_support_pool_contracts(
                {case_id: store},
                splits=splits,
                require_no_edge_topology=True,
            )
        except Exception as exc:
            bad_cases.append(
                {
                    "case_id": case_id,
                    "error": str(exc),
                }
            )

    edge_pruning_error = ""
    edge_pruning_task_ids: list[str] = []
    edge_pruning_native_repo = ""
    if args.check_edge_pruning_inputs:
        (
            edge_pruning_task_ids,
            edge_pruning_native_repo,
            edge_pruning_error,
        ) = _run_edge_pruning_input_guard(args)

    payload: dict[str, object] = {
        "feature_bank_root": str(Path(args.feature_bank_root)),
        "benchmark": args.benchmark,
        "splits": [split.value for split in splits],
        "n_cases": len(selected_case_ids),
        "expected_case_ids": expected_case_ids,
        "n_expected_cases": len(expected_case_ids),
        "missing_expected_case_ids": missing_expected_case_ids,
        "n_missing_expected_cases": len(missing_expected_case_ids),
        "require_curated_atb": bool(args.require_curated_atb),
        "required_curated_atb_error": required_curated_atb_error,
        "n_graph_hash_present": graph_hash_present,
        "n_bad_cases": len(bad_cases),
        "bad_cases": bad_cases,
        "check_edge_pruning_inputs": bool(args.check_edge_pruning_inputs),
        "edge_pruning_task_ids": edge_pruning_task_ids,
        "edge_pruning_native_repo": edge_pruning_native_repo,
        "edge_pruning_error": edge_pruning_error,
    }
    preflight_errors = []
    if required_curated_atb_error:
        preflight_errors.append(required_curated_atb_error)
    if bad_cases:
        preflight_errors.append(
            "Support-pool contract failures were found for "
            f"{len(bad_cases)} case(s): {[item['case_id'] for item in bad_cases]}."
        )
    if edge_pruning_error:
        preflight_errors.append(edge_pruning_error)
    payload["preflight_error"] = " ".join(preflight_errors)
    return payload


def main() -> None:
    args = parse_args()
    with redirect_stdout(sys.stderr):
        payload = _build_preflight_payload(args)
    output = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n")
    print(output)
    if payload["preflight_error"]:
        raise SystemExit(payload["preflight_error"])


if __name__ == "__main__":
    main()
