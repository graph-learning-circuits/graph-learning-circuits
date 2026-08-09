"""Build task-local MIB localization feature banks."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from mi.data import FeatureBankLayout, materialize_mib_task_feature_bank
from mi.data.mib import list_quick_mib_task_ids
from mi.utils.paths import get_cache_dir
from scripts.line_graph.resources import tl_model_parallel_n_devices_for_feature_bank


def _configure_memory_profile(enabled: bool | None) -> None:
    if enabled is not None:
        os.environ["MI_MEMORY_PROFILE"] = "1" if enabled else "0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the deterministic public-test localization feature bank for "
            "one or more MIB tasks."
        )
    )
    parser.add_argument(
        "--task-id",
        dest="task_ids",
        action="append",
        help="MIB task ID. Repeat for multiple tasks; defaults to the quick task set.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=get_cache_dir() / "raw_feature_bank",
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--n-devices", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--complete-component-roles",
        action="store_true",
        help=(
            "Validate and record the complete component-role payload required by "
            "structural-heterograph learners."
        ),
    )
    parser.add_argument(
        "--memory-profile",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _configure_memory_profile(args.memory_profile)
    task_ids = args.task_ids or list_quick_mib_task_ids()
    layout = FeatureBankLayout(args.output_dir)
    for task_id in task_ids:
        n_devices = (
            int(args.n_devices)
            if args.n_devices is not None
            else tl_model_parallel_n_devices_for_feature_bank(task_id, args.device)
        )
        manifest = materialize_mib_task_feature_bank(
            task_id,
            layout=layout,
            batch_size=args.batch_size,
            device=args.device,
            n_devices=n_devices,
            require_complete_component_roles=args.complete_component_roles,
        )
        print(
            f"Materialized {manifest.benchmark}/{manifest.case_id}: "
            f"nodes={manifest.graph.num_nodes} edges={manifest.graph.num_edges} "
            f"examples={manifest.shards[0].example_count}"
        )


if __name__ == "__main__":
    main()
