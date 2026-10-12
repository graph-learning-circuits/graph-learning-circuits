"""Train one selected hyperparameter setting with one seed."""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Mapping
from pathlib import Path

from mi.data.feature_source import configure_runtime_feature_jax_platform_for_argv

configure_runtime_feature_jax_platform_for_argv(sys.argv)

import numpy as np
import torch

from config.graph_learning_hpo import STUDY_MANIFEST, validate_line_graph_backend
from mi.data.feature_bank import FeatureBankLayout
from mi.data.feature_bank_dataset import FeatureBankSplit
from mi.data.feature_source import (
    FEATURE_SOURCE_CHOICES,
    FEATURE_SOURCE_FEATURE_BANK,
    normalize_feature_source,
)
from mi.data.interpbench_case_selection import (
    resolve_maintained_interpbench_case_ids,
    resolve_staged_maintained_interpbench_case_ids,
)
from mi.data.interpbench_program_analysis import load_structural_program_split_record
from mi.data.runtime_interpbench_feature_store import (
    select_runtime_interpbench_case_stores,
)
from mi.importance.hpo.protocol import (
    assert_line_graph_run_artifacts_reusable,
    line_graph_runtime_contract_fields,
    resolve_line_graph_hpo_alignment_input_dim,
    resolve_line_graph_hpo_feature_attention_aligner_hparams,
    resolve_line_graph_hpo_feature_attention_max_batch_size,
    resolve_line_graph_hpo_feature_attention_role_dim,
    resolve_line_graph_hpo_max_steps,
    resolve_line_graph_hpo_modular_selection,
    resolve_line_graph_hpo_run_hparams,
    resolve_line_graph_hpo_support_example_limit,
    validate_line_graph_hpo_selection_metadata,
    validate_line_graph_hpo_selection_row_config,
    validate_line_graph_hpo_study_contract,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DIRGNN_CONVOLUTION_GRAPHCONV,
    normalize_dirgnn_convolution,
)
from mi.importance.modular_pipeline import (
    GRAPH_LEARNING_DAGFORMER,
    GRAPH_LEARNING_DIRGNN,
)
from mi.importance.training.graph_learner import (
    CHECKPOINT_POLICY_BEST,
    build_line_graph_backend,
    create_line_graph_trainer,
    current_dagformer_operator_contract,
    current_dirgnn_operator_contract,
    preflight_support_pool_contracts,
    require_no_removed_dagformer_config_fields,
    save_line_graph_run,
    select_case_stores,
    validate_store_metadata_compatibility,
)
from mi.utils.paths import ensure_output_dir_allowed
from mi.utils.progress import progress_stage
from mi.utils.structural_splits import (
    DEFAULT_STRUCTURAL_SPLIT_NAME,
    active_structural_split_name,
    select_structural_split,
)
from scripts.post_hpo_plan import (
    load_plan as load_post_hpo_plan,
)
from scripts.post_hpo_plan import (
    plan_row as load_post_hpo_plan_row,
)
from scripts.post_hpo_plan import (
    plan_split_name as post_hpo_plan_split_name,
)


def _require_dagformer_operator_match(
    *,
    operator_contract: Mapping[str, object],
) -> None:
    """Raise ValueError if the built DAGformer operator differs from the expected one."""
    if dict(operator_contract) != current_dagformer_operator_contract():
        raise ValueError(
            "Training did not build the pinned GraphTransformer of DAGformer."
        )


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--post-hpo-plan", required=True)
    parser.add_argument("--post-hpo-row-index", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--feature-bank-root", default="")
    parser.add_argument(
        "--feature-source",
        choices=FEATURE_SOURCE_CHOICES,
        default=FEATURE_SOURCE_FEATURE_BANK,
    )
    parser.add_argument("--runtime-feature-device", default="cpu")
    parser.add_argument("--runtime-feature-batch-size", type=int, default=8)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--split", default=DEFAULT_STRUCTURAL_SPLIT_NAME)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--telemetry-every-steps", type=int, default=0)
    args = parser.parse_args()
    if args.post_hpo_row_index < 0:
        parser.error("--post-hpo-row-index must be non-negative.")
    select_structural_split(args.split)
    return args


def main() -> None:
    args = parse_args()
    post_hpo_plan = load_post_hpo_plan(args.post_hpo_plan)
    plan_split = post_hpo_plan_split_name(post_hpo_plan)
    if plan_split != active_structural_split_name():
        raise ValueError("The final training plan and --split name different splits.")
    if int(args.seed) not in post_hpo_plan.get("post_hpo_seeds", []):
        raise ValueError("The training seed is absent from the final training plan.")
    post_hpo_row = load_post_hpo_plan_row(post_hpo_plan, args.post_hpo_row_index)
    backend = validate_line_graph_backend(
        post_hpo_row["backend"], surface="Final training"
    )
    selected_hpo_row = post_hpo_row.get("selected_hpo_row")
    if not isinstance(selected_hpo_row, Mapping):
        raise ValueError("The final training plan row is missing selected_hpo_row.")
    hpo_selection = dict(selected_hpo_row)
    validate_line_graph_hpo_selection_row_config(
        hpo_selection,
        backend=backend,
        path=args.post_hpo_plan,
    )
    validate_line_graph_hpo_selection_metadata(
        hpo_selection,
        surface="Final training plan row",
        require_complete=True,
    )
    selected_config = dict(hpo_selection["config"])
    modular_selection = resolve_line_graph_hpo_modular_selection(hpo_selection)
    resolved_alignment_input_dim = resolve_line_graph_hpo_alignment_input_dim(
        hpo_selection
    )
    resolved_support_example_limit = resolve_line_graph_hpo_support_example_limit(
        selection_row=hpo_selection,
        cli_support_example_limit=None,
        surface="Final training",
    )
    resolved_feature_attention_max_batch_size = (
        resolve_line_graph_hpo_feature_attention_max_batch_size(
            selection_row=hpo_selection,
            cli_feature_attention_max_batch_size=None,
            surface="Final training",
        )
    )
    resolved_feature_attention_num_layers, resolved_feature_attention_num_heads = (
        resolve_line_graph_hpo_feature_attention_aligner_hparams(
            selection_row=hpo_selection,
            cli_feature_attention_num_layers=None,
            cli_feature_attention_num_heads=None,
            surface="Final training",
        )
    )
    resolved_feature_attention_role_dim = (
        resolve_line_graph_hpo_feature_attention_role_dim(hpo_selection)
    )
    run_hparams = resolve_line_graph_hpo_run_hparams(hpo_selection)
    resolved_max_steps = resolve_line_graph_hpo_max_steps(hpo_selection)
    dirgnn_convolution = normalize_dirgnn_convolution(
        selected_config.get("dirgnn_convolution", DIRGNN_CONVOLUTION_GRAPHCONV)
    )
    if backend == GRAPH_LEARNING_DIRGNN:
        run_hparams["dirgnn_convolution"] = dirgnn_convolution
    require_no_removed_dagformer_config_fields(
        selected_config,
        backend=backend,
        surface="The selected hyperparameter setting",
    )
    args.output_dir = str(
        ensure_output_dir_allowed(args.output_dir, surface="Final training")
    )
    _set_global_seed(args.seed)
    feature_source = normalize_feature_source(args.feature_source)
    checkpoint_policy = CHECKPOINT_POLICY_BEST
    if feature_source == FEATURE_SOURCE_FEATURE_BANK:
        if not str(args.feature_bank_root).strip():
            raise ValueError(
                "--feature-bank-root is required when --feature-source=feature_bank."
            )
        layout = FeatureBankLayout(Path(args.feature_bank_root))
        case_ids = resolve_maintained_interpbench_case_ids(
            layout,
            raw_case_ids="",
            purpose="train",
            require_curated_atb=True,
        )
        held_out_case_ids = list(load_structural_program_split_record().test_case_ids)
    else:
        layout = None
        case_ids = resolve_staged_maintained_interpbench_case_ids(
            raw_case_ids="",
            purpose="train",
            require_curated_atb=True,
        )
        held_out_case_ids = resolve_staged_maintained_interpbench_case_ids(
            raw_case_ids="",
            purpose="held_out_eval",
            require_curated_atb=True,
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
        surface="Final training",
    )
    with progress_stage(
        "final training store selection", details=f"cases={len(case_ids)}"
    ):
        if feature_source == FEATURE_SOURCE_FEATURE_BANK:
            stores = select_case_stores(
                layout, benchmark="interpbench", case_ids=case_ids
            )
        else:
            stores = select_runtime_interpbench_case_stores(
                case_ids,
                batch_size=int(args.runtime_feature_batch_size),
                materialize_device=str(args.runtime_feature_device),
                train_support_size=resolved_support_example_limit,
                val_support_size=resolved_support_example_limit,
            )
    with progress_stage(
        "final training support pool check", details=f"cases={len(case_ids)}"
    ):
        preflight_support_pool_contracts(stores, splits=(FeatureBankSplit.TRAIN,))
    runtime_contract_fields = line_graph_runtime_contract_fields(
        modular_selection=modular_selection,
        alignment_input_dim=resolved_alignment_input_dim,
        feature_attention_role_dim=resolved_feature_attention_role_dim,
        feature_attention_num_layers=resolved_feature_attention_num_layers,
        feature_attention_num_heads=resolved_feature_attention_num_heads,
    )
    trainer_arg_payload = {
        **vars(args),
        "backend": backend,
        "case_ids": "",
        "require_curated_atb": True,
        "dirgnn_convolution": dirgnn_convolution,
        "max_steps": hpo_selection["protocol"]["max_steps"],
        "eval_every_steps": 0,
        "patience_evals": 0,
        "checkpoint_policy": checkpoint_policy,
        "feature_source": feature_source,
        "support_example_limit": resolved_support_example_limit,
        "feature_attention_max_batch_size": resolved_feature_attention_max_batch_size,
        "feature_attention_role_dim": resolved_feature_attention_role_dim,
        **run_hparams,
        **runtime_contract_fields,
    }
    setup = build_line_graph_backend(
        backend,
        hidden_dim=int(run_hparams["hidden_dim"]),
        num_layers=int(run_hparams["num_layers"]),
        num_heads=int(run_hparams["num_heads"]),
        dropout=float(run_hparams["dropout"]),
        use_bn=bool(run_hparams["use_bn"]),
        max_context_edges_per_batch=int(run_hparams["max_context_edges_per_batch"]),
        fully_connected_eval_contexts_per_batch=int(
            run_hparams["fully_connected_eval_contexts_per_batch"]
        ),
        top_k=None,
        feature_alignment=str(modular_selection.feature_alignment),
        alignment_input_dim=resolved_alignment_input_dim,
        feature_attention_max_batch_size=resolved_feature_attention_max_batch_size,
        feature_attention_role_dim=resolved_feature_attention_role_dim,
        feature_attention_num_layers=resolved_feature_attention_num_layers,
        feature_attention_num_heads=resolved_feature_attention_num_heads,
        modular_selection=modular_selection,
        dirgnn_convolution=dirgnn_convolution,
    )
    study_arm_name = selected_config.get("study_arm_name")
    operator_contract = setup.dagformer_operator_contract
    if backend == GRAPH_LEARNING_DAGFORMER:
        if not isinstance(operator_contract, dict):
            raise ValueError("The DAGformer setup is missing its operator settings.")
        _require_dagformer_operator_match(
            operator_contract=operator_contract,
        )
    arm = STUDY_MANIFEST.arm(str(study_arm_name))
    if arm.modular_selection != modular_selection or arm.grid != backend:
        raise ValueError(
            "The selected hyperparameter setting does not match its GCL configuration."
        )
    if backend == GRAPH_LEARNING_DIRGNN and (
        setup.dirgnn_operator_contract
        != current_dirgnn_operator_contract(dirgnn_convolution)
    ):
        raise ValueError(
            "The training setup does not match its selected DirGNN operator."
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
        hpo_selection=dict(hpo_selection),
        trainer_contract={
            "seed": int(args.seed),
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
            "eval_every_steps": 0,
            "patience_evals": 0,
        },
        expected_dagformer_operator_contract=setup.dagformer_operator_contract,
        checkpoint_policy=checkpoint_policy,
        surface="Final training",
    )
    validate_store_metadata_compatibility(stores, setup=setup)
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
        training_qkv_targets=str(run_hparams.get("training_qkv_targets", "pooled")),
    )
    result = trainer.train(
        stores,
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
            "hpo_selection": dict(hpo_selection),
        },
        checkpoint_policy=checkpoint_policy,
    )
    print(f"Saved checkpoint to {artifacts.checkpoint_path}")
    print(f"Saved metrics to {artifacts.metrics_path}")
    print(
        "Training finished: "
        f"final_step={artifacts.best_step} "
        f"final_loss={artifacts.final_loss:.4f}"
    )


if __name__ == "__main__":
    main()
