"""Train and compare the graph-learner backends on one cached InterpBench feature bank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import textwrap
from typing import Mapping, Sequence

import numpy as np
import torch

from config.line_graph_hpo import (
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    parse_line_graph_backends,
)
from mi.data.exact_circuit_classes import load_staged_circuit_cases
from mi.data.interpbench_program_analysis import (
    default_structural_split_spec_path,
    load_structural_split_spec,
)
from mi.data.feature_bank import FeatureBankLayout
from mi.data.line_graph_feature_bank import LineGraphSplit
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_ALIGNMENT_TOP_K,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_CHOICES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    ModularPipelineSelection,
    feature_alignment_uses_feature_attention,
)
from mi.importance.training.line_graph_experiment import (
    CHECKPOINT_POLICY_BEST,
    build_line_graph_backend,
    create_line_graph_trainer,
    line_graph_modular_variant_suffix,
    preflight_support_pool_contracts,
    prewarm_support_pool_caches,
    resolve_support_pool_top_k,
    save_line_graph_run,
    select_case_stores,
    validate_store_metadata_compatibility,
    write_comparison_summary,
)
from mi.utils.run_tracking import (
    WandbConfig,
    build_run_tracker,
    default_run_provenance,
    parse_wandb_tags,
)
from mi.utils.paths import ensure_output_dir_allowed
from scripts.line_graph.line_graph_hpo_utils import (
    assert_line_graph_run_artifacts_reusable,
    apply_line_graph_hpo_overrides,
    extract_line_graph_run_hparams,
    line_graph_hpo_summary_backends,
    line_graph_runtime_contract_fields,
    load_line_graph_hpo_selection_row,
    normalize_line_graph_run_hparams,
    resolve_line_graph_hpo_feature_attention_aligner_hparams,
    resolve_line_graph_hpo_feature_attention_max_batch_size,
    resolve_line_graph_hpo_feature_attention_role_dim,
    resolve_line_graph_hpo_max_steps,
    resolve_line_graph_hpo_runtime_contract,
    resolve_line_graph_hpo_support_example_limit,
    validate_line_graph_hpo_study_contract,
)
from scripts.line_graph.interpbench_case_selection import (
    infer_interpbench_data_root,
    maintained_interpbench_structural_holdout_case_ids,
    resolve_maintained_interpbench_case_ids,
)
from scripts.line_graph.line_graph_eval_utils import build_feature_bank_content_identity


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--feature-bank-root",
        type=str,
        required=True,
        help="Root of the cached feature store to train from.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write each backend's checkpoint and metrics into.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--backends",
        type=str,
        default="",
        help=(
            "Comma-separated backends to train. "
            "Omit to take the backends recorded in --hpo-summary."
        ),
    )
    parser.add_argument(
        "--case-ids",
        type=str,
        default="",
        help="Comma-separated cases to train on. Omit to use the whole staged bank.",
    )
    parser.add_argument(
        "--require-curated-atb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When --case-ids is omitted, require the whole staged InterpBench and ATB "
            "bank to be cached."
        ),
    )
    parser.add_argument(
        "--hpo-summary",
        type=str,
        default="",
        help=(
            "Path to the completed search summary whose selected configuration "
            "this comparison trains. Required."
        ),
    )
    parser.add_argument(
        "--require-complete-hpo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refuse to train from a search summary whose runs did not all finish.",
    )
    parser.add_argument(
        "--feature-alignment",
        type=str,
        choices=(FEATURE_ALIGNMENT_FEATURE_ATTENTION,),
        default=FEATURE_ALIGNMENT_FEATURE_ATTENTION,
        help="Module that maps each model's variable-width features to a fixed width.",
    )
    parser.add_argument(
        "--alignment-input-dim",
        type=int,
        default=0,
        help=(
            "Fixed input width the feature-attention aligner maps every case to. "
            "Required."
        ),
    )
    parser.add_argument(
        "--feature-attention-max-batch-size",
        type=int,
        default=0,
        help=(
            "Batch size for feature-attention chunking. "
            "Zero takes the value from --hpo-summary, or the built-in default without one."
        ),
    )
    parser.add_argument(
        "--feature-attention-num-layers",
        type=int,
        default=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
        help="Depth of the TabPFN-backed feature-attention aligner.",
    )
    parser.add_argument(
        "--feature-attention-role-dim",
        type=int,
        default=LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
        help="Per-role width of the TabPFN-backed feature-attention aligner.",
    )
    parser.add_argument(
        "--feature-attention-num-heads",
        type=int,
        default=LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
        help="Attention-head count of the TabPFN-backed feature-attention aligner.",
    )
    parser.add_argument(
        "--support-example-limit",
        type=int,
        default=0,
        help=(
            "Cap on support examples per case. "
            "Zero takes the value from --hpo-summary, or the built-in default without one."
        ),
    )
    parser.add_argument(
        "--feature-creation",
        type=str,
        choices=(FEATURE_CREATION_RAW,),
        default=FEATURE_CREATION_RAW,
        help=(
            "Feature-creation module to use. "
            "The selection recorded in --hpo-summary takes precedence over this flag."
        ),
    )
    parser.add_argument(
        "--graph-transformation",
        type=str,
        choices=(
            GRAPH_TRANSFORMATION_LINE_DIGRAPH,
            GRAPH_TRANSFORMATION_HETEROGRAPH,
        ),
        default=GRAPH_TRANSFORMATION_LINE_DIGRAPH,
        help=(
            "Graph representation to train on. "
            "The selection recorded in --hpo-summary takes precedence over this flag."
        ),
    )
    parser.add_argument(
        "--graph-connectivity",
        type=str,
        choices=GRAPH_CONNECTIVITY_CHOICES,
        default=GRAPH_CONNECTIVITY_OBSERVED,
        help=(
            "Which edges the graph learner sees. "
            "Observed is the benchmark's own graph; no_edges and complete_dag are controls."
        ),
    )
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=0,
        help=(
            "Unused: must stay at 0, because this comparison keeps no internal "
            "validation split."
        ),
    )
    parser.add_argument(
        "--patience-evals",
        type=int,
        default=0,
        help=(
            "Unused: must stay at 0, because this comparison keeps no internal "
            "validation split."
        ),
    )
    parser.add_argument(
        "--cases-per-step",
        type=int,
        default=1,
        help="Cases drawn per training step.",
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--use-bn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable DAGformer normalization layers.",
    )
    parser.add_argument(
        "--use-gumbel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable DAGformer Gumbel training samples.",
    )
    parser.add_argument(
        "--max-context-edges-per-batch",
        type=int,
        default=0,
        help="Cap the context edges per DAGformer batch. Zero keeps the whole context in one batch.",
    )
    parser.add_argument(
        "--prewarm-support-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load every case's support features before the first step, instead of on demand.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--telemetry-every-steps",
        type=int,
        default=0,
        help="Steps between timing and memory samples. Zero disables them.",
    )
    parser.add_argument("--wandb-mode", type=str, default="disabled")
    parser.add_argument("--wandb-project", type=str, default="line-graph-circuit-learning")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-group", type=str, default="")
    parser.add_argument("--wandb-tags", type=str, default="")
    return parser.parse_args()

def _cli_modular_selection(args: argparse.Namespace) -> ModularPipelineSelection:
    feature_creation = str(args.feature_creation)
    raw_backend = str(getattr(args, "backend", "") or "").strip()
    if not raw_backend:
        requested_backends = [
            item.strip()
            for item in str(getattr(args, "backends", "") or "").split(",")
            if item.strip()
        ]
        raw_backend = (
            requested_backends[0]
            if len(requested_backends) == 1
            else GRAPH_LEARNING_DAGFORMER
        )
    return ModularPipelineSelection(
        feature_creation=feature_creation,
        feature_alignment=str(args.feature_alignment),
        graph_transformation=str(args.graph_transformation),
        graph_learning=raw_backend,
        graph_connectivity=str(
            getattr(args, "graph_connectivity", GRAPH_CONNECTIVITY_OBSERVED)
        ),
    )

def _training_scope_label(
    *,
    benchmark_family_counts: Mapping[str, int],
) -> str:
    interpbench_count = int(benchmark_family_counts.get("interpbench", 0))
    additional_count = int(
        benchmark_family_counts.get("additional_tracrbench", 0)
    )
    if interpbench_count > 0 and additional_count > 0:
        return "interpbench_with_additional_tracrbench"
    if additional_count > 0:
        return "additional_tracrbench_only"
    return "interpbench_original_only"


def _training_scope_provenance(
    *,
    case_ids: Sequence[str],
    data_root: Path | None = None,
) -> dict[str, object]:
    source_by_case_id = {
        str(case.case_id): str(getattr(case, "source", "")).strip()
        for case in load_staged_circuit_cases(
            data_root=data_root,
            recover_exact_nodes=False,
        )
    }
    benchmark_family_counts = {
        "interpbench": 0,
        "additional_tracrbench": 0,
    }
    unknown_case_ids: list[str] = []
    for case_id in case_ids:
        source = source_by_case_id.get(str(case_id), "")
        if source == "original":
            benchmark_family_counts["interpbench"] += 1
            continue
        if source == "new":
            benchmark_family_counts["additional_tracrbench"] += 1
            continue
        unknown_case_ids.append(str(case_id))
    if unknown_case_ids:
        raise ValueError(
            "Maintained full-bank comparison could not resolve training-scope "
            f"provenance for case IDs: {sorted(unknown_case_ids)}."
        )
    training_scope_label = _training_scope_label(
        benchmark_family_counts=benchmark_family_counts
    )
    return {
        "training_scope_label": training_scope_label,
        "training_scope_benchmark_family_counts": benchmark_family_counts,
        "training_has_additional_tracrbench": (
            benchmark_family_counts["additional_tracrbench"] > 0
        ),
        "training_is_original_only": (
            benchmark_family_counts["additional_tracrbench"] == 0
        ),
    }


def _persist_comparison_summary_fields(
    summary_path: Path,
    *,
    fields: Mapping[str, object],
) -> None:
    if not summary_path.exists():
        return
    try:
        payload = json.loads(summary_path.read_text())
    except json.JSONDecodeError:
        return
    if not isinstance(payload, dict):
        return
    payload.update(dict(fields))
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _comparison_summary_path(
    output_dir: Path,
    *,
    modular_selection: ModularPipelineSelection | None,
) -> Path:
    suffix = line_graph_modular_variant_suffix(modular_selection)
    return output_dir / f"comparison_summary{suffix}.json"


def _normalized_summary_case_ids(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    return sorted(str(case_id) for case_id in value)


def _comparison_summary_fingerprint(
    *,
    case_ids: Sequence[str],
) -> dict[str, object]:
    return {
        "case_ids": sorted(str(case_id) for case_id in case_ids),
    }


def _raise_if_comparison_summary_contract_conflict(
    summary_path: Path,
    *,
    case_ids: Sequence[str],
) -> None:
    if not summary_path.exists():
        return
    try:
        existing = json.loads(summary_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Refusing to overwrite malformed comparison summary at {summary_path}."
        ) from exc
    if not isinstance(existing, Mapping):
        raise ValueError(
            f"Refusing to overwrite malformed comparison summary at {summary_path}."
        )
    existing_fingerprint = _comparison_summary_fingerprint(
        case_ids=(
            existing.get("training_case_ids")
            if isinstance(existing.get("training_case_ids"), list)
            else existing.get("case_ids", [])
        ),
    )
    requested_fingerprint = _comparison_summary_fingerprint(
        case_ids=case_ids,
    )
    if existing_fingerprint != requested_fingerprint:
        raise ValueError(
            "Refusing to overwrite comparison summary with a different training or "
            f"held-out evaluation contract at {summary_path}. Use a clean output "
            "directory or a distinct comparison root."
        )


def main() -> None:
    args = parse_args()
    args.output_dir = str(
        ensure_output_dir_allowed(
            args.output_dir,
            surface="Maintained full-bank comparison",
        )
    )
    if int(args.eval_every_steps) != 0 or int(args.patience_evals) != 0:
        raise ValueError(
            "The maintained full-bank compare path runs without an internal "
            "InterpBench validation split. Leave --eval-every-steps=0 and "
            "--patience-evals=0."
        )
    if not str(args.hpo_summary).strip():
        raise ValueError(
            "Maintained full-bank comparison performs held-out evaluation and "
            "therefore requires --hpo-summary from the completed grouped HPO "
            "selection being promoted."
        )
    if not bool(args.require_complete_hpo):
        raise ValueError(
            "Maintained full-bank comparison requires a seed-complete HPO "
            "selection; do not pass --no-require-complete-hpo."
        )
    _set_global_seed(args.seed)
    layout = FeatureBankLayout(Path(args.feature_bank_root))
    case_ids = resolve_maintained_interpbench_case_ids(
        layout,
        raw_case_ids=args.case_ids,
        purpose="train",
        require_curated_atb=args.require_curated_atb,
    )
    if not case_ids:
        raise ValueError("No cached training-bank cases selected for training.")

    stores = select_case_stores(layout, benchmark="interpbench", case_ids=case_ids)
    preflight_support_pool_contracts(
        stores,
        splits=(LineGraphSplit.TRAIN,),
    )
    train_feature_bank_identity = build_feature_bank_content_identity(
        layout,
        benchmark="interpbench",
        case_ids=case_ids,
    )
    training_scope_provenance = _training_scope_provenance(
        case_ids=case_ids,
        data_root=infer_interpbench_data_root(layout),
    )

    requested_backends = str(args.backends).strip()
    backends = parse_line_graph_backends(
        (
            requested_backends
            if requested_backends
            else line_graph_hpo_summary_backends(args.hpo_summary)
        ),
        surface="maintained full-bank comparison",
        allow_disabled=True,
    )
    if not backends:
        raise ValueError("Expected at least one backend in --backends.")

    output_dir = Path(args.output_dir)
    runs = []
    summary_modular_selection: ModularPipelineSelection | None = None
    for backend in backends:
        _set_global_seed(args.seed)
        hpo_selection = (
            load_line_graph_hpo_selection_row(
                args.hpo_summary,
                backend=backend,
                require_complete=True,
            )
            if args.hpo_summary
            else None
        )
        if int(args.feature_attention_max_batch_size) < 0:
            raise ValueError("--feature-attention-max-batch-size must be non-negative.")
        if int(args.support_example_limit) < 0:
            raise ValueError("--support-example-limit must be non-negative.")
        resolved_support_example_limit = resolve_line_graph_hpo_support_example_limit(
            selection_row=hpo_selection,
            cli_support_example_limit=(
                int(args.support_example_limit)
                if int(args.support_example_limit) > 0
                else None
            ),
            surface="Maintained full-bank comparison",
        )
        if hpo_selection is None and resolved_support_example_limit is None:
            resolved_support_example_limit = LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT
        resolved_feature_attention_max_batch_size = (
            resolve_line_graph_hpo_feature_attention_max_batch_size(
                selection_row=hpo_selection,
                cli_feature_attention_max_batch_size=(
                    int(args.feature_attention_max_batch_size)
                    if int(args.feature_attention_max_batch_size) > 0
                    else None
                ),
                surface="Maintained full-bank comparison",
            )
        )
        modular_selection, resolved_alignment_input_dim = resolve_line_graph_hpo_runtime_contract(
            selection_row=hpo_selection,
            cli_modular_selection=_cli_modular_selection(args),
            cli_alignment_input_dim=int(args.alignment_input_dim),
            surface="Maintained full-bank comparison",
        )
        (
            resolved_feature_attention_num_layers,
            resolved_feature_attention_num_heads,
        ) = resolve_line_graph_hpo_feature_attention_aligner_hparams(
            selection_row=hpo_selection,
            cli_feature_attention_num_layers=(
                int(
                    getattr(
                        args,
                        "feature_attention_num_layers",
                        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
                    )
                )
                if feature_alignment_uses_feature_attention(
                    modular_selection.feature_alignment
                )
                else None
            ),
            cli_feature_attention_num_heads=(
                int(
                    getattr(
                        args,
                        "feature_attention_num_heads",
                        LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
                    )
                )
                if feature_alignment_uses_feature_attention(
                    modular_selection.feature_alignment
                )
                else None
            ),
            surface="Maintained full-bank comparison",
        )
        resolved_feature_attention_role_dim = resolve_line_graph_hpo_feature_attention_role_dim(
            hpo_selection
        )
        if (
            hpo_selection is None
            and feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        ):
            resolved_feature_attention_role_dim = int(
                getattr(
                    args,
                    "feature_attention_role_dim",
                    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
                )
            )
        if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment):
            resolved_feature_attention_role_dim = None
        if hpo_selection is not None:
            structural_split_spec_path = default_structural_split_spec_path()
            structural_holdout_case_ids = maintained_interpbench_structural_holdout_case_ids(
                layout
            )
            validate_line_graph_hpo_study_contract(
                selection_row=hpo_selection,
                feature_bank_root=args.feature_bank_root,
                case_ids=case_ids,
                full_case_bank_ids=case_ids,
                held_out_case_ids=structural_holdout_case_ids,
                support_example_limit=resolved_support_example_limit,
                feature_attention_max_batch_size=resolved_feature_attention_max_batch_size,
                feature_attention_role_dim=resolved_feature_attention_role_dim,
                feature_attention_num_layers=resolved_feature_attention_num_layers,
                feature_attention_num_heads=resolved_feature_attention_num_heads,
                surface="Maintained full-bank comparison",
                structural_split_spec_path=structural_split_spec_path,
                structural_split_spec_payload=load_structural_split_spec(
                    structural_split_spec_path
                ),
            )
        run_hparams = apply_line_graph_hpo_overrides(
            extract_line_graph_run_hparams(args),
            dict(hpo_selection["config"]) if hpo_selection is not None else None,
        )
        if (
            hpo_selection is None
            and resolved_feature_attention_max_batch_size is None
            and feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
        ):
            resolved_feature_attention_max_batch_size = (
                LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE
            )
        if not feature_alignment_uses_feature_attention(modular_selection.feature_alignment):
            resolved_feature_attention_max_batch_size = None
        summary_modular_selection = modular_selection
        run_hparams = normalize_line_graph_run_hparams(
            run_hparams,
            modular_selection=modular_selection,
        )
        resolved_max_steps = resolve_line_graph_hpo_max_steps(
            hpo_selection,
            default_max_steps=int(args.max_steps),
        )
        runtime_contract_fields = line_graph_runtime_contract_fields(
            modular_selection=modular_selection,
            alignment_input_dim=resolved_alignment_input_dim,
            feature_attention_role_dim=resolved_feature_attention_role_dim,
            feature_attention_num_layers=resolved_feature_attention_num_layers,
            feature_attention_num_heads=resolved_feature_attention_num_heads,
        )
        trainer_arg_payload = {
            **vars(args),
            "support_example_limit": resolved_support_example_limit,
            "feature_attention_max_batch_size": resolved_feature_attention_max_batch_size,
            "feature_attention_role_dim": resolved_feature_attention_role_dim,
            **run_hparams,
            **runtime_contract_fields,
        }
        if args.prewarm_support_cache:
            prewarm_setup = build_line_graph_backend(
                backend,
                hidden_dim=int(run_hparams["hidden_dim"]),
                num_layers=int(run_hparams["num_layers"]),
                num_heads=int(run_hparams["num_heads"]),
                dropout=float(run_hparams["dropout"]),
                use_bn=bool(run_hparams["use_bn"]),
                use_gumbel=bool(run_hparams["use_gumbel"]),
                max_context_edges_per_batch=int(
                    run_hparams["max_context_edges_per_batch"]
                ),
                top_k=(
                    int(run_hparams["top_k"])
                    if modular_selection.feature_alignment == FEATURE_ALIGNMENT_TOP_K
                    else None
                ),
                feature_alignment=str(modular_selection.feature_alignment),
                alignment_input_dim=resolved_alignment_input_dim,
                feature_attention_max_batch_size=resolved_feature_attention_max_batch_size,
                feature_attention_role_dim=resolved_feature_attention_role_dim,
                feature_attention_num_layers=resolved_feature_attention_num_layers,
                feature_attention_num_heads=resolved_feature_attention_num_heads,
                modular_selection=modular_selection,
            )
            support_top_k = resolve_support_pool_top_k(
                feature_alignment_spec=prewarm_setup.feature_alignment_spec,
                top_k=prewarm_setup.top_k,
            )
            prewarm_support_pool_caches(
                stores,
                splits=(LineGraphSplit.TRAIN,),
                top_k=support_top_k,
                feature_alignment_spec=prewarm_setup.feature_alignment_spec,
                graph_connectivity=prewarm_setup.graph_connectivity,
            )
        setup = build_line_graph_backend(
            backend,
            hidden_dim=int(run_hparams["hidden_dim"]),
            num_layers=int(run_hparams["num_layers"]),
            num_heads=int(run_hparams["num_heads"]),
            dropout=float(run_hparams["dropout"]),
            use_bn=bool(run_hparams["use_bn"]),
            use_gumbel=bool(run_hparams["use_gumbel"]),
            max_context_edges_per_batch=int(
                run_hparams["max_context_edges_per_batch"]
            ),
            top_k=(
                int(run_hparams["top_k"])
                if modular_selection.feature_alignment == FEATURE_ALIGNMENT_TOP_K
                else None
            ),
            feature_alignment=str(modular_selection.feature_alignment),
            alignment_input_dim=resolved_alignment_input_dim,
            feature_attention_max_batch_size=resolved_feature_attention_max_batch_size,
            feature_attention_role_dim=resolved_feature_attention_role_dim,
            feature_attention_num_layers=resolved_feature_attention_num_layers,
            feature_attention_num_heads=resolved_feature_attention_num_heads,
            modular_selection=modular_selection,
        )
        validate_store_metadata_compatibility(stores, setup=setup)
        run_label = setup.run_label
        run_dir = output_dir / run_label
        checkpoint_path = run_dir / setup.checkpoint_name
        metrics_path = run_dir / setup.metrics_name
        assert_line_graph_run_artifacts_reusable(
            checkpoint_path=checkpoint_path,
            metrics_path=metrics_path,
            backend=backend,
            case_ids=case_ids,
            modular_selection=modular_selection.to_dict(),
            feature_alignment_spec=(
                None
                if setup.feature_alignment_spec is None
                else setup.feature_alignment_spec.to_dict()
            ),
            hpo_selection=None if hpo_selection is None else dict(hpo_selection),
            feature_bank_identity=train_feature_bank_identity,
            trainer_contract={
                "seed": int(args.seed),
                "resolved_max_steps": resolved_max_steps,
                "resolved_hparams": dict(run_hparams),
                "alignment_input_dim": resolved_alignment_input_dim,
                "feature_attention_max_batch_size": resolved_feature_attention_max_batch_size,
                "feature_attention_role_dim": resolved_feature_attention_role_dim,
                "feature_attention_num_layers": resolved_feature_attention_num_layers,
                "feature_attention_num_heads": resolved_feature_attention_num_heads,
                "support_example_limit": resolved_support_example_limit,
                "eval_every_steps": 0,
                "patience_evals": 0,
            },
            surface="Maintained full-bank comparison",
        )
        tracker = build_run_tracker(
            wandb_config=WandbConfig(
                project=args.wandb_project,
                entity=args.wandb_entity or None,
                group=args.wandb_group or None,
                job_type="line_graph_compare",
                mode=args.wandb_mode,
                tags=parse_wandb_tags(args.wandb_tags),
                name=f"line-graph-compare-{run_label}",
            ),
            run_config={
                **trainer_arg_payload,
                "backend": backend,
                "run_label": run_label,
                "case_ids": case_ids,
                "resolved_max_steps": resolved_max_steps,
                "resolved_hparams": dict(run_hparams),
                "resolved_alignment_input_dim": resolved_alignment_input_dim,
                "resolved_feature_attention_max_batch_size": (
                    resolved_feature_attention_max_batch_size
                ),
                "resolved_support_example_limit": resolved_support_example_limit,
                "hpo_selection": None if hpo_selection is None else dict(hpo_selection),
                "feature_bank_identity": train_feature_bank_identity,
                "feature_metadata": setup.feature_metadata.to_metadata_dict(),
                **training_scope_provenance,
                **default_run_provenance(),
            },
        )
        tracking = dict(tracker.run_info())
        trainer = create_line_graph_trainer(
            setup,
            device=args.device,
            max_steps=resolved_max_steps,
            learning_rate=float(run_hparams["learning_rate"]),
            weight_decay=float(run_hparams["weight_decay"]),
            cases_per_step=int(run_hparams["cases_per_step"]),
            eval_every_steps=0,
            patience_evals=0,
            selection_metric="auroc",
            seed=args.seed,
            telemetry_every_steps=args.telemetry_every_steps,
            support_example_limit=resolved_support_example_limit,
            tracker=tracker,
        )
        print(
            "[line-graph-compare] "
            f"backend={backend} run={run_label} cases={','.join(case_ids)}"
        )
        try:
            result = trainer.train(
                stores,
            )
            artifacts = save_line_graph_run(
                run_dir,
                setup=setup,
                result=result,
                case_ids=case_ids,
                trainer_args={
                    **trainer_arg_payload,
                    "resolved_max_steps": resolved_max_steps,
                    "resolved_hparams": dict(run_hparams),
                    "hpo_selection": None if hpo_selection is None else dict(hpo_selection),
                    "feature_bank_identity": train_feature_bank_identity,
                    **training_scope_provenance,
                    "tracking": tracking,
                },
                checkpoint_policy=CHECKPOINT_POLICY_BEST,
            )
            tracker.log_summary(
                {
                    "best_step": artifacts.best_step,
                    "best_metric": artifacts.best_metric,
                    "final_loss": artifacts.final_loss,
                }
            )
            tracker.log_artifact(
                artifacts.checkpoint_path,
                name=f"{run_label}-checkpoint",
                artifact_type="model",
            )
            tracker.log_artifact(
                artifacts.metrics_path,
                name=f"{run_label}-metrics",
                artifact_type="metrics",
            )
            runs.append(artifacts)
            print(
                "[line-graph-compare] "
                f"backend={backend} run={run_label} "
                f"final_step={artifacts.best_step} "
                f"final_loss={artifacts.final_loss:.4f}",
            )

        finally:
            tracker.finish()

    requested_summary_path = _comparison_summary_path(
        output_dir,
        modular_selection=summary_modular_selection,
    )
    _raise_if_comparison_summary_contract_conflict(
        requested_summary_path,
        case_ids=case_ids,
    )
    summary_path = write_comparison_summary(
        requested_summary_path,
        benchmark="interpbench",
        case_ids=case_ids,
        runs=runs,
        heldout_evaluations=None,
    )
    _persist_comparison_summary_fields(
        summary_path,
        fields=training_scope_provenance,
    )
    print(f"Saved comparison summary to {summary_path}")


if __name__ == "__main__":
    main()
