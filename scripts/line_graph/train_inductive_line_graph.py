"""Train one graph-learner backend on the cached feature bank.

One configuration, no search and no cross-validation, so this fits on a single GPU.
Run preflight_line_graph_feature_bank.py first to confirm the selected cases are cached.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import random
import sys
import textwrap
import time

from scripts.line_graph.feature_source import (
    configure_runtime_feature_jax_platform_for_argv,
)

configure_runtime_feature_jax_platform_for_argv(sys.argv)

import numpy as np
import torch

from config.line_graph_hpo import (
    LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    LINE_GRAPH_MAINTAINED_BACKENDS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_MAX_BATCH_SIZE,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
    LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    LINE_GRAPH_LOG_STUDY_MANIFEST,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    validate_line_graph_backend,
)
from mi.data.interpbench_program_analysis import (
    default_structural_split_spec_path,
    load_structural_split_spec,
)
from mi.data.feature_bank import (
    FeatureBankLayout,
    INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT,
)
from mi.data.line_graph_feature_bank import LineGraphSplit
from mi.data.runtime_interpbench_feature_store import (
    select_runtime_interpbench_case_stores,
    summarize_runtime_interpbench_materialization,
)
from mi.evaluation.runtime_timing import (
    STAGE_TIMING_FILENAME,
    synchronize_runtime_devices,
)
from mi.file_io import atomic_write_text
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_ALIGNMENT_TOP_K,
    FEATURE_CREATION_RAW,
    GRAPH_CONNECTIVITY_CHOICES,
    GRAPH_CONNECTIVITY_OBSERVED,
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
    GRAPH_TRANSFORMATION_HETEROGRAPH,
    GRAPH_TRANSFORMATION_LINE_DIGRAPH,
    ModularPipelineSelection,
    feature_alignment_uses_feature_attention,
)
from mi.importance.learned.backends.factorized_attention import (
    DAGFORMER_ATTENTION_BACKENDS,
    DAGFORMER_ATTENTION_FACTORIZED,
    DAGFORMER_ATTENTION_QUADRATIC,
    DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER,
    DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
    DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
    require_resolved_dagformer_tau,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DIRGNN_CONVOLUTION_CHOICES,
    DIRGNN_CONVOLUTION_GRAPHCONV,
    normalize_dirgnn_convolution,
)
from mi.importance.training.line_graph_experiment import (
    CHECKPOINT_POLICY_CHOICES,
    CHECKPOINT_POLICY_NONE,
    build_line_graph_backend,
    current_dirgnn_operator_contract,
    create_line_graph_trainer,
    preflight_support_pool_contracts,
    prewarm_support_pool_caches,
    normalize_checkpoint_policy,
    resolve_support_pool_top_k,
    save_line_graph_run,
    select_case_stores,
    validate_store_metadata_compatibility,
)
from mi.utils.run_tracking import (
    WandbConfig,
    build_run_tracker,
    default_run_provenance,
    parse_wandb_tags,
)
from mi.utils.paths import ensure_output_dir_allowed
from mi.utils.progress import progress_stage
from scripts.line_graph.line_graph_hpo_utils import (
    assert_line_graph_run_artifacts_reusable,
    apply_line_graph_hpo_overrides,
    extract_line_graph_run_hparams,
    line_graph_runtime_contract_fields,
    load_line_graph_hpo_selection_row,
    normalize_line_graph_run_hparams,
    resolve_line_graph_hpo_feature_attention_aligner_hparams,
    resolve_line_graph_hpo_feature_attention_max_batch_size,
    resolve_line_graph_hpo_feature_attention_role_dim,
    resolve_line_graph_hpo_support_example_limit,
    resolve_line_graph_hpo_max_steps,
    resolve_line_graph_hpo_runtime_contract,
    validate_line_graph_hpo_selection_metadata,
    validate_line_graph_hpo_selection_row_config,
    validate_line_graph_hpo_study_contract,
)
from scripts.line_graph.interpbench_case_selection import (
    maintained_interpbench_structural_holdout_case_ids,
    resolve_maintained_interpbench_case_ids,
    resolve_staged_maintained_interpbench_case_ids,
)
from scripts.line_graph.feature_source import (
    FEATURE_SOURCE_CHOICES,
    FEATURE_SOURCE_FEATURE_BANK,
    FEATURE_SOURCE_RUNTIME,
    normalize_feature_source,
)
from scripts.line_graph.line_graph_eval_utils import (
    build_feature_bank_content_identity,
    build_runtime_interpbench_content_identity,
)
from scripts.line_graph.log_post_hpo_contract import (
    load_plan as load_log_post_hpo_plan,
    plan_row as load_log_post_hpo_plan_row,
    require_promotion_runtime_data_identity,
    require_training_binding as require_log_post_hpo_training_binding,
)
from scripts.line_graph.utils import (
    build_source_checkout_provenance,
    canonical_source_checkout_binding,
)


DEFAULT_FULL_BANK_TRAIN_MAX_STEPS = 1000
DEFAULT_FULL_BANK_TRAIN_HPARAMS = {
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "cases_per_step": 1,
    "hidden_dim": 64,
    "num_layers": 2,
    "num_heads": 4,
    "dropout": 0.1,
    "use_bn": True,
    "use_gumbel": True,
    "max_context_edges_per_batch": 0,
    "feature_attention_role_dim": LINE_GRAPH_FEATURE_ATTENTION_ROLE_DIM,
    "feature_attention_num_layers": LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_LAYERS,
    "feature_attention_num_heads": LINE_GRAPH_MAINTAINED_FEATURE_ATTENTION_NUM_HEADS,
}


def _write_post_hpo_stage_timing(
    output_dir: Path,
    payload: Mapping[str, object],
) -> None:
    atomic_write_text(
        output_dir / STAGE_TIMING_FILENAME,
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n",
    )


def _post_hpo_stage_timing(
    *,
    row: Mapping[str, object],
    stores: Mapping[str, object],
    outer_elapsed_s: float,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "scope": "log_post_hpo_promotion",
        "task_index": row["task_index"],
        "arm_name": row["arm_name"],
        "seed": row["seed"],
        "case_count": len(stores),
        "outer_interval": "main_entry_through_training",
        "outer_elapsed_s": outer_elapsed_s,
        "runtime_case_materialization": (
            summarize_runtime_interpbench_materialization(list(stores.values()))
        ),
    }


def _resolve_training_dirgnn_convolution(
    *,
    requested: object,
    selected_config: Mapping[str, object],
    has_hpo_selection: bool,
) -> str:
    resolved = normalize_dirgnn_convolution(requested)
    if has_hpo_selection:
        expected = normalize_dirgnn_convolution(
            selected_config.get(
                "dirgnn_convolution",
                DIRGNN_CONVOLUTION_GRAPHCONV,
            )
        )
        if resolved != expected:
            raise ValueError(
                "--dirgnn-convolution contradicts the selected HPO operator."
            )
    return resolved


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _require_log_study_projection_binding(
    *,
    selected_config: Mapping[str, object],
    realized_projection_sha256: object,
    direct_selection: bool,
) -> None:
    """Validate the process-local projection without making it shared HPO science."""
    field = "log_study_projection_manifest_sha256"
    if (
        not isinstance(realized_projection_sha256, str)
        or len(realized_projection_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in realized_projection_sha256
        )
    ):
        raise ValueError(
            "Canonical LoG promotion lacks a valid realized projection manifest."
        )
    if direct_selection:
        if field in selected_config:
            raise ValueError(
                "Direct LoG promotion must not carry a fold-local projection "
                "manifest in its shared selected configuration."
            )
        return
    if realized_projection_sha256 != selected_config.get(field):
        raise ValueError(
            "Canonical LoG promotion projection buffers do not match the HPO row."
        )


def _require_log_study_dagformer_operator_binding(
    *,
    selected_config: Mapping[str, object],
    operator_contract: Mapping[str, object],
    direct_selection: bool,
) -> None:
    """Validate the selected attention backend against its realized operator."""
    attention_backend = selected_config.get("dagformer_attention_backend")
    projection_manifest = operator_contract.get("projection_manifest")
    projection_sha256 = (
        projection_manifest.get("manifest_sha256")
        if isinstance(projection_manifest, Mapping)
        else None
    )
    if attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
        if (
            operator_contract.get("attention_backend")
            != DAGFORMER_ATTENTION_FACTORIZED
        ):
            raise ValueError(
                "Canonical factorized LoG training changed its operator."
            )
        _require_log_study_projection_binding(
            selected_config=selected_config,
            realized_projection_sha256=projection_sha256,
            direct_selection=direct_selection,
        )
    elif attention_backend == DAGFORMER_ATTENTION_QUADRATIC:
        if (
            operator_contract.get("attention_backend")
            != DAGFORMER_ATTENTION_QUADRATIC
            or projection_manifest is not None
            or "log_study_projection_manifest_sha256" in selected_config
            or "dagformer_tau" in selected_config
        ):
            raise ValueError(
                "Canonical quadratic LoG training changed its operator."
            )
    else:
        raise ValueError(
            "Canonical LoG training has an unsupported attention backend."
        )
    if operator_contract.get("dagformer_tau") != selected_config.get("dagformer_tau"):
        raise ValueError(
            "Canonical LoG promotion temperature does not match the HPO row."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--feature-bank-root",
        type=str,
        default="",
        help="Root of the cached feature store to train from.",
    )
    parser.add_argument(
        "--feature-source",
        type=str,
        choices=FEATURE_SOURCE_CHOICES,
        default=FEATURE_SOURCE_FEATURE_BANK,
        help=(
            "Feature source for support episodes. "
            "'feature_bank' reads cached graph/shard files; 'runtime' materializes "
            "the same raw payloads in memory from staged InterpBench artifacts."
        ),
    )
    parser.add_argument(
        "--runtime-feature-device",
        type=str,
        default="cpu",
        help="Device used for runtime feature materialization when --feature-source=runtime.",
    )
    parser.add_argument(
        "--runtime-feature-batch-size",
        type=int,
        default=8,
        help="Prompt-pool batch size for runtime feature materialization.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write the checkpoint and metrics into.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=LINE_GRAPH_MAINTAINED_BACKENDS[0],
        help="Graph learner to train.",
    )
    parser.add_argument(
        "--dirgnn-convolution",
        choices=DIRGNN_CONVOLUTION_CHOICES,
        default=DIRGNN_CONVOLUTION_GRAPHCONV,
        help="Convolution operator to use inside the DirGNN backend.",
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
        help="Search summary whose selected configuration to train.",
    )
    parser.add_argument(
        "--log-post-hpo-plan",
        type=str,
        default="",
        help=(
            "Retraining plan written by the post-search stage. "
            "Omit it, and --log-post-hpo-task-index, to train a single configuration directly."
        ),
    )
    parser.add_argument(
        "--log-post-hpo-task-index",
        type=int,
        default=-1,
        help="Row of --log-post-hpo-plan to run, as a zero-based index.",
    )
    parser.add_argument(
        "--require-complete-hpo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refuse to train from a search summary whose runs did not all finish.",
    )
    parser.add_argument(
        "--hpo-selection-source",
        choices=("current_checkout", "parent_checkout"),
        default="current_checkout",
        help=(
            "Whether --hpo-summary was produced by this checkout or by the checkout "
            "that ran the search."
        ),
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
        "--feature-creation",
        type=str,
        choices=(FEATURE_CREATION_RAW,),
        default=FEATURE_CREATION_RAW,
        help="Feature-creation module to use.",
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
            "Graph representation to train on: the line digraph, or the "
            "component-edge incidence graph."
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
    parser.add_argument("--max-steps", type=int, default=DEFAULT_FULL_BANK_TRAIN_MAX_STEPS)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_FULL_BANK_TRAIN_HPARAMS["learning_rate"],
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_FULL_BANK_TRAIN_HPARAMS["weight_decay"],
    )
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=0,
        help=(
            "Unused: must stay at 0, because training keeps no internal "
            "validation split."
        ),
    )
    parser.add_argument(
        "--patience-evals",
        type=int,
        default=0,
        help=(
            "Unused: must stay at 0, because training keeps no internal "
            "validation split."
        ),
    )
    parser.add_argument(
        "--cases-per-step",
        type=int,
        default=DEFAULT_FULL_BANK_TRAIN_HPARAMS["cases_per_step"],
        help="Cases drawn per training step.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=DEFAULT_FULL_BANK_TRAIN_HPARAMS["hidden_dim"],
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=DEFAULT_FULL_BANK_TRAIN_HPARAMS["num_layers"],
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        default=DEFAULT_FULL_BANK_TRAIN_HPARAMS["num_heads"],
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=DEFAULT_FULL_BANK_TRAIN_HPARAMS["dropout"],
    )
    parser.add_argument(
        "--use-bn",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_FULL_BANK_TRAIN_HPARAMS["use_bn"],
        help="Enable DAGformer normalization layers.",
    )
    parser.add_argument(
        "--use-gumbel",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_FULL_BANK_TRAIN_HPARAMS["use_gumbel"],
        help="Enable DAGformer Gumbel training samples.",
    )
    parser.add_argument(
        "--dagformer-attention-backend",
        choices=DAGFORMER_ATTENTION_BACKENDS,
        default=None,
        help=(
            "DAGformer attention implementation: quadratic, or the factorized "
            "approximation."
        ),
    )
    parser.add_argument(
        "--dagformer-tau",
        type=float,
        default=None,
        help=(
            "Temperature for factorized DAGformer attention. "
            "Required with that backend; the search records the selected value."
        ),
    )
    parser.add_argument(
        "--max-context-edges-per-batch",
        type=int,
        default=DEFAULT_FULL_BANK_TRAIN_HPARAMS["max_context_edges_per_batch"],
        help=(
            "Cap the context edges per DAGformer batch. "
            "Zero keeps the whole context in one batch."
        ),
    )
    parser.add_argument(
        "--feature-attention-max-batch-size",
        type=int,
        default=0,
        help=(
            "Batch size for feature-attention chunking. "
            "Zero uses the built-in default."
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
        "--prewarm-support-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Load every case's support features before the first step, instead of on demand.",
    )
    parser.add_argument(
        "--support-example-limit",
        type=int,
        default=LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
        help=(
            "Cap on support examples loaded from each cached pool. "
            "Zero loads the whole pool."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--telemetry-every-steps",
        type=int,
        default=0,
        help="Steps between timing and memory samples. Zero disables them.",
    )
    parser.add_argument(
        "--checkpoint-policy",
        type=str,
        choices=CHECKPOINT_POLICY_CHOICES,
        default=CHECKPOINT_POLICY_NONE,
        help=(
            "Model checkpoint saving policy. The default writes metrics only; "
            "use 'best' to keep a checkpoint for retraining or held-out evaluation."
        ),
    )
    parser.add_argument("--wandb-mode", type=str, default="disabled")
    parser.add_argument("--wandb-project", type=str, default="line-graph-circuit-learning")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-group", type=str, default="")
    parser.add_argument("--wandb-tags", type=str, default="")
    return parser.parse_args()


def _cli_modular_selection(args: argparse.Namespace) -> ModularPipelineSelection:
    feature_creation = str(args.feature_creation)
    return ModularPipelineSelection(
        feature_creation=feature_creation,
        feature_alignment=str(args.feature_alignment),
        graph_transformation=str(args.graph_transformation),
        graph_learning=str(getattr(args, "backend", "") or GRAPH_LEARNING_DAGFORMER),
        graph_connectivity=str(
            getattr(args, "graph_connectivity", GRAPH_CONNECTIVITY_OBSERVED)
        ),
    )


def main() -> None:
    outer_started_at = time.perf_counter()
    args = parse_args()
    raw_log_post_hpo_plan = str(
        getattr(args, "log_post_hpo_plan", "")
    ).strip()
    raw_log_post_hpo_task_index = int(
        getattr(args, "log_post_hpo_task_index", -1)
    )
    if bool(raw_log_post_hpo_plan) != (raw_log_post_hpo_task_index >= 0):
        raise ValueError(
            "Canonical LoG promotion requires both --log-post-hpo-plan and "
            "--log-post-hpo-task-index, or neither."
        )
    raw_requested_attention_backend = getattr(
        args,
        "dagformer_attention_backend",
        None,
    )
    requested_dagformer_attention_backend = (
        None
        if raw_requested_attention_backend in {None, ""}
        else str(raw_requested_attention_backend)
    )
    requested_dagformer_tau = getattr(args, "dagformer_tau", None)
    has_hpo_selection = bool(
        str(getattr(args, "hpo_summary", "")).strip()
        or raw_log_post_hpo_plan
    )
    if (
        requested_dagformer_attention_backend == DAGFORMER_ATTENTION_FACTORIZED
        and requested_dagformer_tau is None
        and not has_hpo_selection
    ):
        require_resolved_dagformer_tau(requested_dagformer_tau)
    if (
        requested_dagformer_attention_backend not in {
            None,
            DAGFORMER_ATTENTION_FACTORIZED,
        }
        and requested_dagformer_tau is not None
        and not has_hpo_selection
    ):
        raise ValueError(
            "--dagformer-tau is only valid with factorized DAGformer attention."
        )
    args.output_dir = str(
        ensure_output_dir_allowed(
            args.output_dir,
            surface="Maintained full-bank training",
        )
    )
    backend = validate_line_graph_backend(
        args.backend,
        surface="maintained full-bank training",
        allow_disabled=True,
    )
    if int(args.eval_every_steps) != 0 or int(args.patience_evals) != 0:
        raise ValueError(
            "The maintained full-bank training path runs without an internal "
            "InterpBench validation split. Leave --eval-every-steps=0 and "
            "--patience-evals=0."
        )
    if str(args.hpo_summary).strip() and not bool(args.require_complete_hpo):
        raise ValueError(
            "Maintained full-bank training from an HPO summary requires a "
            "seed-complete HPO selection; do not pass --no-require-complete-hpo."
        )
    hpo_selection_source = str(
        getattr(args, "hpo_selection_source", "current_checkout")
    )
    if hpo_selection_source not in {"current_checkout", "parent_checkout"}:
        raise ValueError(
            "--hpo-selection-source must be current_checkout or parent_checkout."
        )
    if (
        hpo_selection_source == "parent_checkout"
        and not str(args.hpo_summary).strip()
        and not raw_log_post_hpo_plan
    ):
        raise ValueError(
            "--hpo-selection-source=parent_checkout requires an HPO summary "
            "or canonical post-HPO plan."
        )
    _set_global_seed(args.seed)
    feature_source = normalize_feature_source(
        getattr(args, "feature_source", FEATURE_SOURCE_FEATURE_BANK)
    )
    checkpoint_policy = normalize_checkpoint_policy(
        getattr(args, "checkpoint_policy", CHECKPOINT_POLICY_NONE)
    )
    if feature_source == FEATURE_SOURCE_FEATURE_BANK:
        if not str(args.feature_bank_root).strip():
            raise ValueError("--feature-bank-root is required when --feature-source=feature_bank.")
        layout = FeatureBankLayout(Path(args.feature_bank_root))
        case_ids = resolve_maintained_interpbench_case_ids(
            layout,
            raw_case_ids=args.case_ids,
            purpose="train",
            require_curated_atb=args.require_curated_atb,
        )
    else:
        layout = None
        case_ids = resolve_staged_maintained_interpbench_case_ids(
            raw_case_ids=args.case_ids,
            purpose="train",
            require_curated_atb=args.require_curated_atb,
        )
    if not case_ids:
        raise ValueError("No maintained InterpBench cases selected for training.")

    log_post_hpo_plan: dict[str, object] | None = None
    log_post_hpo_row: dict[str, object] | None = None
    direct_log_post_hpo_selection = False
    if raw_log_post_hpo_plan:
        log_post_hpo_plan = load_log_post_hpo_plan(raw_log_post_hpo_plan)
        log_post_hpo_row = load_log_post_hpo_plan_row(
            log_post_hpo_plan,
            raw_log_post_hpo_task_index,
        )
        direct_log_post_hpo_selection = (
            "hpo_selection_evidence" in log_post_hpo_row
        )
    if args.hpo_summary:
        hpo_selection = load_line_graph_hpo_selection_row(
            args.hpo_summary,
            backend=backend,
            require_complete=args.require_complete_hpo,
            require_current_source_checkout=(
                hpo_selection_source == "current_checkout"
            ),
        )
    elif log_post_hpo_row is not None:
        selected_hpo_row = log_post_hpo_row.get("selected_hpo_row")
        if not isinstance(selected_hpo_row, Mapping):
            raise ValueError(
                "Canonical LoG promotion plan lacks its selected HPO row."
            )
        hpo_selection = dict(selected_hpo_row)
        if not direct_log_post_hpo_selection:
            validate_line_graph_hpo_selection_row_config(
                hpo_selection,
                backend=backend,
                path=raw_log_post_hpo_plan,
            )
        validate_line_graph_hpo_selection_metadata(
            hpo_selection,
            surface="Canonical LoG promotion plan selection",
            require_complete=True,
            require_current_source_checkout=False,
        )
    else:
        hpo_selection = None
    source_checkout_provenance = build_source_checkout_provenance()
    log_post_hpo_promotion: dict[str, object] | None = None
    if raw_log_post_hpo_plan:
        if hpo_selection is None:
            raise ValueError(
                "Canonical LoG promotion requires an HPO selection."
            )
        source_checkout_provenance = canonical_source_checkout_binding(
            source_checkout_provenance
        )
        assert log_post_hpo_plan is not None
        assert log_post_hpo_row is not None
        log_post_hpo_promotion = require_log_post_hpo_training_binding(
            log_post_hpo_plan,
            log_post_hpo_row,
            backend=backend,
            seed=int(args.seed),
            hpo_selection=hpo_selection,
            hpo_summary_path=args.hpo_summary,
            output_dir=args.output_dir,
            feature_source=feature_source,
            feature_bank_root=str(args.feature_bank_root).strip(),
            runtime_feature_device=str(args.runtime_feature_device),
            runtime_feature_batch_size=int(args.runtime_feature_batch_size),
            device=str(args.device),
            hpo_selection_source=hpo_selection_source,
            checkpoint_policy=checkpoint_policy,
            source_checkout=source_checkout_provenance,
        )
    modular_selection, resolved_alignment_input_dim = resolve_line_graph_hpo_runtime_contract(
        selection_row=hpo_selection,
        cli_modular_selection=_cli_modular_selection(args),
        cli_alignment_input_dim=int(args.alignment_input_dim),
        surface="Maintained full-bank training",
    )
    resolved_support_example_limit = resolve_line_graph_hpo_support_example_limit(
        selection_row=hpo_selection,
        cli_support_example_limit=int(args.support_example_limit),
        surface="Maintained full-bank training",
    )
    raw_feature_attention_max_batch_size = int(
        getattr(args, "feature_attention_max_batch_size", 0)
    )
    if raw_feature_attention_max_batch_size < 0:
        raise ValueError("--feature-attention-max-batch-size must be non-negative.")
    resolved_feature_attention_max_batch_size = (
        resolve_line_graph_hpo_feature_attention_max_batch_size(
            selection_row=hpo_selection,
            cli_feature_attention_max_batch_size=(
                raw_feature_attention_max_batch_size
                if raw_feature_attention_max_batch_size > 0
                else None
            ),
            surface="Maintained full-bank training",
        )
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
            if feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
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
            if feature_alignment_uses_feature_attention(modular_selection.feature_alignment)
            else None
        ),
        surface="Maintained full-bank training",
    )
    resolved_feature_attention_role_dim = resolve_line_graph_hpo_feature_attention_role_dim(
        hpo_selection
    )
    if hpo_selection is None and feature_alignment_uses_feature_attention(
        modular_selection.feature_alignment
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

    with progress_stage(
        "line-graph full-bank store selection",
        details=f"cases={len(case_ids)}",
    ):
        if feature_source == FEATURE_SOURCE_FEATURE_BANK:
            assert layout is not None
            stores = select_case_stores(
                layout,
                benchmark="interpbench",
                case_ids=case_ids,
            )
        else:
            stores = select_runtime_interpbench_case_stores(
                case_ids,
                batch_size=int(getattr(args, "runtime_feature_batch_size", 8)),
                materialize_device=str(getattr(args, "runtime_feature_device", "cpu")),
                train_support_size=resolved_support_example_limit,
                val_support_size=resolved_support_example_limit,
            )
    with progress_stage(
        "line-graph full-bank support preflight",
        details=f"cases={len(case_ids)}",
    ):
        preflight_support_pool_contracts(
            stores,
            splits=(LineGraphSplit.TRAIN,),
        )
    with progress_stage(
        "line-graph full-bank feature-source identity",
        details=f"cases={len(case_ids)}",
    ):
        if feature_source == FEATURE_SOURCE_FEATURE_BANK:
            assert layout is not None
            feature_bank_identity = build_feature_bank_content_identity(
                layout,
                benchmark="interpbench",
                case_ids=case_ids,
            )
        else:
            runtime_identity_kwargs = {
                "case_ids": case_ids,
                "train_support_size": resolved_support_example_limit,
            }
            if hpo_selection is not None:
                runtime_identity_kwargs["validation_example_count"] = (
                    INTERPBENCH_HPO_VALIDATION_EXAMPLE_COUNT
                )
            else:
                runtime_identity_kwargs["val_support_size"] = resolved_support_example_limit
            feature_bank_identity = build_runtime_interpbench_content_identity(
                **runtime_identity_kwargs
            )
    if hpo_selection is not None:
        structural_split_spec_path = default_structural_split_spec_path()
        held_out_case_ids = (
            maintained_interpbench_structural_holdout_case_ids(layout)
            if layout is not None
            else resolve_staged_maintained_interpbench_case_ids(
                raw_case_ids="",
                purpose="held_out_eval",
                require_curated_atb=args.require_curated_atb,
            )
        )
        validate_line_graph_hpo_study_contract(
            selection_row=hpo_selection,
            feature_bank_root=args.feature_bank_root,
            case_ids=case_ids,
            full_case_bank_ids=case_ids,
            held_out_case_ids=held_out_case_ids,
            support_example_limit=resolved_support_example_limit,
            feature_attention_max_batch_size=resolved_feature_attention_max_batch_size,
            feature_attention_role_dim=resolved_feature_attention_role_dim,
            feature_attention_num_layers=resolved_feature_attention_num_layers,
            feature_attention_num_heads=resolved_feature_attention_num_heads,
            feature_source=feature_source,
            feature_source_identity=feature_bank_identity,
            surface="Maintained full-bank training",
            structural_split_spec_path=structural_split_spec_path,
            structural_split_spec_payload=load_structural_split_spec(
                structural_split_spec_path
            ),
            require_current_source_checkout=(
                hpo_selection_source == "current_checkout"
            ),
        )
    run_hparams = apply_line_graph_hpo_overrides(
        extract_line_graph_run_hparams(args),
        dict(hpo_selection["config"]) if hpo_selection is not None else None,
    )
    run_hparams = normalize_line_graph_run_hparams(
        run_hparams,
        modular_selection=modular_selection,
    )
    selected_config = (
        dict(hpo_selection["config"])
        if hpo_selection is not None and isinstance(hpo_selection.get("config"), dict)
        else {}
    )
    dirgnn_convolution = _resolve_training_dirgnn_convolution(
        requested=getattr(
            args,
            "dirgnn_convolution",
            DIRGNN_CONVOLUTION_GRAPHCONV,
        ),
        selected_config=selected_config,
        has_hpo_selection=hpo_selection is not None,
    )
    if backend == GRAPH_LEARNING_DIRGNN:
        run_hparams["dirgnn_convolution"] = dirgnn_convolution
    selected_attention_backend = selected_config.get(
        "dagformer_attention_backend"
    )
    if (
        selected_attention_backend is not None
        and requested_dagformer_attention_backend is not None
        and requested_dagformer_attention_backend != selected_attention_backend
    ):
        raise ValueError(
            "--dagformer-attention-backend contradicts the selected HPO operator."
        )
    dagformer_attention_backend = str(
        selected_attention_backend
        if selected_attention_backend is not None
        else (
            requested_dagformer_attention_backend
            if requested_dagformer_attention_backend is not None
            else DAGFORMER_ATTENTION_QUADRATIC
        )
    )
    selected_dagformer_tau = selected_config.get("dagformer_tau")
    if dagformer_attention_backend == DAGFORMER_ATTENTION_FACTORIZED:
        if (
            selected_dagformer_tau is not None
            and requested_dagformer_tau is not None
            and float(requested_dagformer_tau) != float(selected_dagformer_tau)
        ):
            raise ValueError("--dagformer-tau contradicts the selected HPO operator.")
        resolved_dagformer_tau = require_resolved_dagformer_tau(
            selected_dagformer_tau
            if selected_dagformer_tau is not None
            else requested_dagformer_tau
        )
        run_hparams["use_bn"] = True
        run_hparams["use_gumbel"] = False
        run_hparams["dagformer_tau"] = resolved_dagformer_tau
    elif requested_dagformer_tau is not None or selected_dagformer_tau is not None:
        raise ValueError(
            "dagformer_tau is only valid with factorized DAGformer attention."
        )
    run_hparams["dagformer_attention_backend"] = dagformer_attention_backend
    run_hparams["dagformer_random_feature_rank"] = (
        selected_config.get(
            "dagformer_random_feature_rank",
            DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
        )
    )
    run_hparams["dagformer_projection_seed"] = (
        selected_config.get(
            "dagformer_projection_seed",
            DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
        )
    )
    run_hparams["dagformer_numerical_stabilizer"] = (
        selected_config.get(
            "dagformer_numerical_stabilizer",
            DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER,
        )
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
        "feature_source": feature_source,
        "source_checkout": dict(source_checkout_provenance),
        "support_example_limit": resolved_support_example_limit,
        "feature_attention_max_batch_size": resolved_feature_attention_max_batch_size,
        "feature_attention_role_dim": resolved_feature_attention_role_dim,
        **run_hparams,
        **runtime_contract_fields,
    }
    if log_post_hpo_promotion is not None:
        trainer_arg_payload["log_post_hpo_promotion"] = dict(
            log_post_hpo_promotion
        )
    setup = build_line_graph_backend(
        backend,
        hidden_dim=int(run_hparams["hidden_dim"]),
        num_layers=int(run_hparams["num_layers"]),
        num_heads=int(run_hparams["num_heads"]),
        dropout=float(run_hparams["dropout"]),
        use_bn=bool(run_hparams["use_bn"]),
        use_gumbel=bool(run_hparams["use_gumbel"]),
        max_context_edges_per_batch=int(run_hparams["max_context_edges_per_batch"]),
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
        dirgnn_convolution=dirgnn_convolution,
        dagformer_attention_backend=dagformer_attention_backend,
        dagformer_random_feature_rank=int(
            run_hparams["dagformer_random_feature_rank"]
        ),
        dagformer_projection_seed=int(run_hparams["dagformer_projection_seed"]),
        dagformer_numerical_stabilizer=float(
            run_hparams["dagformer_numerical_stabilizer"]
        ),
        dagformer_tau=(
            run_hparams.get("dagformer_tau")
            if dagformer_attention_backend == DAGFORMER_ATTENTION_FACTORIZED
            else None
        ),
    )
    log_study_arm_name = selected_config.get("log_study_arm_name")
    if log_study_arm_name is not None:
        arm = LINE_GRAPH_LOG_STUDY_MANIFEST.arm(str(log_study_arm_name))
        if arm.modular_selection != modular_selection or arm.grid != backend:
            raise ValueError(
                "Canonical LoG promotion selection does not match its runtime arm."
            )
        operator_contract = setup.dagformer_operator_contract
        if backend == GRAPH_LEARNING_DAGFORMER:
            if not isinstance(operator_contract, dict):
                raise ValueError("Canonical LoG DAGformer setup lacks operator identity.")
            _require_log_study_dagformer_operator_binding(
                selected_config=selected_config,
                operator_contract=operator_contract,
                direct_selection=direct_log_post_hpo_selection,
            )
        elif backend == GRAPH_LEARNING_DIRGNN and (
            setup.dirgnn_operator_contract
            != current_dirgnn_operator_contract(dirgnn_convolution)
        ):
            raise ValueError(
                "Canonical LoG promotion setup does not match its selected "
                "DirGNN operator."
            )
    assert_line_graph_run_artifacts_reusable(
        checkpoint_path=Path(args.output_dir) / setup.checkpoint_name,
        metrics_path=Path(args.output_dir) / setup.metrics_name,
        backend=backend,
        case_ids=case_ids,
        modular_selection=modular_selection.to_dict(),
        feature_alignment_spec=(
            None
            if setup.feature_alignment_spec is None
            else setup.feature_alignment_spec.to_dict()
        ),
        hpo_selection=None if hpo_selection is None else dict(hpo_selection),
        feature_bank_identity=feature_bank_identity,
        trainer_contract={
            "seed": int(args.seed),
            "source_checkout": dict(source_checkout_provenance),
            "feature_source": feature_source,
            "checkpoint_policy": checkpoint_policy,
            "resolved_max_steps": resolved_max_steps,
            "resolved_hparams": dict(run_hparams),
            "alignment_input_dim": resolved_alignment_input_dim,
            "feature_attention_max_batch_size": resolved_feature_attention_max_batch_size,
            "feature_attention_role_dim": resolved_feature_attention_role_dim,
            "feature_attention_num_layers": resolved_feature_attention_num_layers,
            "feature_attention_num_heads": resolved_feature_attention_num_heads,
            "support_example_limit": resolved_support_example_limit,
            "hpo_selection_source": hpo_selection_source if hpo_selection is not None else "",
            "eval_every_steps": 0,
            "patience_evals": 0,
            **(
                {
                    "log_post_hpo_promotion": dict(
                        log_post_hpo_promotion
                    )
                }
                if log_post_hpo_promotion is not None
                else {}
            ),
        },
        expected_dagformer_operator_contract=setup.dagformer_operator_contract,
        checkpoint_policy=checkpoint_policy,
        surface="Maintained full-bank training",
    )
    if args.prewarm_support_cache:
        support_top_k = resolve_support_pool_top_k(
            feature_alignment_spec=setup.feature_alignment_spec,
            top_k=setup.top_k,
        )
        prewarm_support_pool_caches(
            stores,
            splits=(LineGraphSplit.TRAIN,),
            top_k=support_top_k,
            feature_alignment_spec=setup.feature_alignment_spec,
            graph_connectivity=setup.graph_connectivity,
            materialize_complete_dag=setup.materialize_complete_dag,
        )
    validate_store_metadata_compatibility(stores, setup=setup)
    run_label = setup.run_label
    tracker = build_run_tracker(
        wandb_config=WandbConfig(
            project=args.wandb_project,
            entity=args.wandb_entity or None,
            group=args.wandb_group or None,
            job_type="line_graph_train",
            mode=args.wandb_mode,
            tags=parse_wandb_tags(args.wandb_tags),
            name=f"line-graph-train-{run_label}-seed{int(args.seed)}",
        ),
        run_config={
            **trainer_arg_payload,
            "backend": backend,
            "run_label": run_label,
            "feature_source": feature_source,
            "resolved_max_steps": resolved_max_steps,
            "resolved_hparams": dict(run_hparams),
            "resolved_alignment_input_dim": resolved_alignment_input_dim,
            "hpo_selection": None if hpo_selection is None else dict(hpo_selection),
            "hpo_selection_source": hpo_selection_source if hpo_selection is not None else "",
            "case_ids": case_ids,
            "feature_bank_identity": feature_bank_identity,
            "feature_metadata": setup.feature_metadata.to_metadata_dict(),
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
    try:
        result = trainer.train(
            stores,
        )
        post_hpo_stage_timing: dict[str, object] | None = None
        if (
            log_post_hpo_row is not None
            and feature_source == FEATURE_SOURCE_RUNTIME
        ):
            synchronize_runtime_devices(args.device)
            post_hpo_stage_timing = _post_hpo_stage_timing(
                row=log_post_hpo_row,
                stores=stores,
                outer_elapsed_s=time.perf_counter() - outer_started_at,
            )
        artifacts = save_line_graph_run(
            Path(args.output_dir),
            setup=setup,
            result=result,
            case_ids=case_ids,
            trainer_args={
                **trainer_arg_payload,
                "backend": backend,
                "resolved_max_steps": resolved_max_steps,
                "resolved_hparams": dict(run_hparams),
                "hpo_selection": None if hpo_selection is None else dict(hpo_selection),
                "hpo_selection_source": hpo_selection_source if hpo_selection is not None else "",
                "feature_bank_identity": feature_bank_identity,
                "tracking": tracking,
            },
            checkpoint_policy=checkpoint_policy,
        )
        if post_hpo_stage_timing is not None:
            _write_post_hpo_stage_timing(
                Path(args.output_dir),
                post_hpo_stage_timing,
            )
        tracker.log_summary(
            {
                "best_step": artifacts.best_step,
                "best_metric": artifacts.best_metric,
                "final_loss": artifacts.final_loss,
            }
        )
        checkpoint_saved = bool(
            getattr(
                artifacts,
                "checkpoint_saved",
                checkpoint_policy != CHECKPOINT_POLICY_NONE,
            )
        )
        checkpoint_policy_text = str(
            getattr(artifacts, "checkpoint_policy", checkpoint_policy)
        )
        if checkpoint_saved:
            tracker.log_artifact(
                artifacts.checkpoint_path,
                name=f"{run_label}-seed{int(args.seed)}-checkpoint",
                artifact_type="model",
            )
        tracker.log_artifact(
            artifacts.metrics_path,
            name=f"{run_label}-seed{int(args.seed)}-metrics",
            artifact_type="metrics",
        )
        if checkpoint_saved:
            print(f"Saved checkpoint to {artifacts.checkpoint_path}")
        else:
            print(f"Skipped model checkpoint save by policy: {checkpoint_policy_text}")
        print(f"Saved metrics to {artifacts.metrics_path}")
        print(
            "Training finished: "
            f"final_step={artifacts.best_step} "
            f"final_loss={artifacts.final_loss:.4f}"
        )
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
