"""Copy bundled AdditionalTracrBench models into the configured data directory."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mi.data.interpbench import (
    ADDITIONAL_TRACRBENCH_CASE_IDS,
    summarize_additional_tracrbench_staging,
)
from mi.utils.paths import get_additional_tracrbench_dir, get_repo_root

BUNDLED_ARTIFACTS_SUBDIR = Path("data") / "additional_tracrbench"


def default_artifacts_source() -> Path:
    return get_repo_root() / BUNDLED_ARTIFACTS_SUBDIR


def _copy_case_artifacts(
    *,
    case_ids: list[str],
    source_root: Path,
    target_root: Path,
) -> list[str]:
    if not source_root.is_dir():
        raise FileNotFoundError(
            f"Expected bundled AdditionalTracrBench files at {source_root}."
        )
    missing = [case_id for case_id in case_ids if not (source_root / case_id).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Bundled AdditionalTracrBench directory {source_root} is missing "
            f"case directories: {', '.join(missing)}."
        )
    if source_root.resolve() == target_root.resolve():
        # The target already holds the bundled files, so nothing is copied.
        return list(case_ids)
    target_root.mkdir(parents=True, exist_ok=True)
    staged: list[str] = []
    for case_id in case_ids:
        source_dir = source_root / case_id
        target_dir = target_root / case_id
        target_dir.mkdir(parents=True, exist_ok=True)
        for source_path in sorted(source_dir.iterdir()):
            if source_path.is_file():
                shutil.copy2(source_path, target_dir / source_path.name)
        staged.append(case_id)
    return staged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy the bundled AdditionalTracrBench case directories into "
            "<data>/additional_tracrbench."
        )
    )
    parser.add_argument("--case-id", dest="case_ids", action="append")
    parser.add_argument(
        "--artifacts-source",
        type=Path,
        default=None,
        help=(
            "Directory with one subdirectory for each case "
            "(default data/additional_tracrbench in the repository)."
        ),
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case_ids = [case_id.strip() for case_id in (args.case_ids or []) if case_id.strip()]
    if not case_ids:
        case_ids = list(ADDITIONAL_TRACRBENCH_CASE_IDS)
    artifacts_source = (
        default_artifacts_source()
        if args.artifacts_source is None
        else args.artifacts_source
    )
    artifacts_dir = (
        get_additional_tracrbench_dir()
        if args.artifacts_dir is None
        else args.artifacts_dir
    )
    _copy_case_artifacts(
        case_ids=case_ids,
        source_root=artifacts_source,
        target_root=artifacts_dir,
    )
    payload = summarize_additional_tracrbench_staging(
        artifacts_root=artifacts_dir,
    )
    payload["requested_case_ids"] = case_ids
    payload["artifacts_source"] = str(artifacts_source)
    payload["artifacts_dir"] = str(artifacts_dir)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
