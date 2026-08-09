"""Prepare or collect the held-out runtime comparison without submitting work."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mi.evaluation.heldout_runtime_protocol import (
    build_heldout_runtime_plan,
    collect_packaged_runtime_observations,
    write_no_submit_package,
)
from mi.utils.paths import get_repo_root


def parse_args() -> argparse.Namespace:
    """Parse the no-submit preparation and collection commands."""
    parser = argparse.ArgumentParser(
        description=(
            "Prepare or collect the launch-blocked held-out runtime comparison."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare",
        help="Generate a deterministic package containing no submission scripts.",
    )
    prepare.add_argument("--repo-root", default=str(get_repo_root()))
    prepare.add_argument(
        "--learned-binding",
        action="append",
        default=[],
        help="Repeat for each independently available promoted seed-0 arm receipt.",
    )
    prepare.add_argument("--output-root", required=True)

    collect = subparsers.add_parser(
        "collect",
        help=(
            "Collect explicit successful, failed, invalid, blocked, unavailable, "
            "and missing observations."
        ),
    )
    collect.add_argument("--repo-root", default=str(get_repo_root()))
    collect.add_argument("--package-root", required=True)
    collect.add_argument(
        "--package-sha256",
        required=True,
        help="Externally recorded SHA-256 of heldout_runtime_package.json.",
    )
    collect.add_argument("--authorization-receipt", required=True)
    collect.add_argument(
        "--authorization-sha256",
        required=True,
        help="Externally recorded SHA-256 of the execution authorization receipt.",
    )
    collect.add_argument("--observations-root", required=True)
    collect.add_argument("--output", required=True)
    return parser.parse_args()


def prepare_package(args: argparse.Namespace) -> dict[str, object]:
    """Build and write one launch-blocked comparison package."""
    repo_root = Path(args.repo_root).resolve()
    plan = build_heldout_runtime_plan(
        repo_root=repo_root,
        learned_binding_paths=[Path(path) for path in args.learned_binding],
    )
    if plan.get("launch_permitted") is not False:
        raise RuntimeError("A no-submit dry run must never be launchable.")
    return write_no_submit_package(
        Path(args.output_root),
        plan,
        repo_root=repo_root,
    )


def collect_package(args: argparse.Namespace) -> dict[str, object]:
    """Collect observations for the fixed paper_16 inventory."""
    repo_root = Path(args.repo_root).resolve()
    package_root = Path(args.package_root).resolve()
    authorization_receipt = Path(args.authorization_receipt).resolve()
    observations_root = Path(args.observations_root).resolve()
    output = Path(args.output).resolve()
    temporary = output.with_suffix(output.suffix + ".tmp")
    for candidate in (output, temporary):
        if (
            _path_is_within(candidate, repo_root)
            or _path_is_within(candidate, package_root)
            or _paths_overlap(candidate, authorization_receipt)
            or _path_is_within(candidate, observations_root)
        ):
            raise ValueError(
                "Collection output and its temporary file must be outside the source, "
                "authenticated package, and raw observation roots."
            )
    collection = collect_packaged_runtime_observations(
        repo_root=repo_root,
        package_root=package_root,
        package_sha256=args.package_sha256,
        authorization_receipt=authorization_receipt,
        authorization_sha256=args.authorization_sha256,
        observations_root=observations_root,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(
        json.dumps(collection, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return collection


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _paths_overlap(left: Path, right: Path) -> bool:
    return _path_is_within(left, right) or _path_is_within(right, left)


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        payload = prepare_package(args)
        print(
            json.dumps(
                {
                    "generation_mode": payload["generation_mode"],
                    "launch_permitted": payload["launch_permitted"],
                    "planned_cell_count": payload["planned_cell_count"],
                    "execution_ready_observation_count": payload[
                        "execution_ready_observation_count"
                    ],
                    "package_sha256": payload["package_sha256"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    collection = collect_package(args)
    print(json.dumps(collection["state_counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
