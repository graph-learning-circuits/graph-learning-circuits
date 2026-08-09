"""Run one held-out runtime measurement in a fresh process and write its record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mi.evaluation.heldout_runtime_executor import execute_packaged_runtime_cell
from mi.utils.paths import get_repo_root


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Execute one already-authorized paper_16 runtime cell and write its "
            "immutable observation. This command never submits scheduler work."
        )
    )
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--package-sha256", required=True)
    parser.add_argument("--authorization-receipt", type=Path, required=True)
    parser.add_argument("--authorization-sha256", required=True)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--observations-root", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--runner-output-root", type=Path, required=True)
    parser.add_argument("--model-cache-dir", type=Path, required=True)
    return parser.parse_args(argv)


def run_from_args(args: argparse.Namespace) -> dict[str, object]:
    """Execute one cell from parsed CLI arguments."""
    return execute_packaged_runtime_cell(
        repo_root=get_repo_root(),
        package_root=args.package_root,
        package_sha256=args.package_sha256,
        authorization_receipt=args.authorization_receipt,
        authorization_sha256=args.authorization_sha256,
        cell_id=args.cell_id,
        observations_root=args.observations_root,
        scratch_root=args.scratch_root,
        cache_root=args.cache_root,
        runner_output_root=args.runner_output_root,
        model_cache_dir=args.model_cache_dir,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    observation = run_from_args(args)
    print(
        json.dumps(
            {
                "cell_id": observation["cell_id"],
                "state": observation["state"],
                "observation_path": str(
                    args.observations_root.resolve()
                    / f"{observation['cell_id']}.json"
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
