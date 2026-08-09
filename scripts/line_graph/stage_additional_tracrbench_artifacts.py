"""Stage bundled AdditionalTracrBench artifacts into the shared data root.

The per-case artifacts ship with the repository under ``data/additional_tracrbench``,
so staging is a local copy and needs no network access.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mi.data.interpbench import (
    ADDITIONAL_TRACRBENCH_CASE_IDS,
    summarize_additional_tracrbench_staging,
)
from mi.utils.paths import (
    get_additional_tracrbench_cases_dir,
    get_additional_tracrbench_dir,
    get_repo_root,
)

BUNDLED_ARTIFACTS_SUBDIR = Path("data") / "additional_tracrbench"
BUNDLED_CASE_MODULES_SUBDIR = Path("data") / "additional_tracrbench_cases"


def default_artifacts_source() -> Path:
    return get_repo_root() / BUNDLED_ARTIFACTS_SUBDIR


def default_case_modules_source() -> Path:
    return get_repo_root() / BUNDLED_CASE_MODULES_SUBDIR


def _copy_case_artifacts(
    *,
    case_ids: list[str],
    source_root: Path,
    target_root: Path,
) -> list[str]:
    if not source_root.is_dir():
        raise FileNotFoundError(
            f"Expected bundled AdditionalTracrBench artifacts at {source_root}."
        )
    missing = [case_id for case_id in case_ids if not (source_root / case_id).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Bundled AdditionalTracrBench artifacts at {source_root} are missing "
            f"case directories: {', '.join(missing)}."
        )
    if source_root.resolve() == target_root.resolve():
        # A data root pointed at the checkout already reads the bundled files.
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


def _resolve_case_module_source_path(source_root: Path, case_id: str) -> Path | None:
    candidates = (
        source_root / f"case_{case_id}.py",
        source_root
        / "circuits_benchmark"
        / "benchmark"
        / "cases"
        / f"case_{case_id}.py",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _copy_case_modules(
    *,
    case_ids: list[str],
    source_root: Path,
    target_root: Path,
) -> list[str]:
    """Copy whichever generated case modules the source tree holds.

    Most AdditionalTracrBench cases have no generated module and reach the
    pipeline through the artifact-only reconstruction path, so an absent source
    tree stages nothing rather than failing.
    """
    if not source_root.is_dir():
        return []
    staged: list[str] = []
    for case_id in case_ids:
        source_path = _resolve_case_module_source_path(source_root, case_id)
        if source_path is None:
            continue
        target_path = target_root / f"case_{case_id}.py"
        if source_path.resolve() != target_path.resolve():
            target_root.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target_path)
        staged.append(case_id)
    return staged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage bundled AdditionalTracrBench artifact directories into "
            "<data>/additional_tracrbench. "
            "Also copies any pre-generated case_<id>.py modules into "
            "<data>/additional_tracrbench_cases."
        )
    )
    parser.add_argument("--case-id", dest="case_ids", action="append")
    parser.add_argument(
        "--artifacts-source",
        type=Path,
        default=None,
        help=(
            "Source tree holding per-case artifact directories. "
            "Defaults to the bundled data/additional_tracrbench."
        ),
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--case-modules-source",
        type=Path,
        default=None,
        help=(
            "Source tree containing generated case_<id>.py modules. "
            "Defaults to the bundled data/additional_tracrbench_cases. "
            "Supports either a flat directory or a nested "
            "circuits_benchmark/benchmark/cases layout."
        ),
    )
    parser.add_argument(
        "--case-modules-dir",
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
    case_modules_source = (
        default_case_modules_source()
        if args.case_modules_source is None
        else args.case_modules_source
    )
    artifacts_dir = (
        get_additional_tracrbench_dir()
        if args.artifacts_dir is None
        else args.artifacts_dir
    )
    case_modules_dir = (
        get_additional_tracrbench_cases_dir()
        if args.case_modules_dir is None
        else args.case_modules_dir
    )
    _copy_case_artifacts(
        case_ids=case_ids,
        source_root=artifacts_source,
        target_root=artifacts_dir,
    )
    staged_case_module_ids = _copy_case_modules(
        case_ids=case_ids,
        source_root=case_modules_source,
        target_root=case_modules_dir,
    )
    payload = summarize_additional_tracrbench_staging()
    payload["requested_case_ids"] = case_ids
    payload["artifacts_source"] = str(artifacts_source)
    payload["artifacts_dir"] = str(artifacts_dir)
    payload["case_modules_source"] = str(case_modules_source)
    payload["case_modules_dir"] = str(case_modules_dir)
    payload["staged_case_module_ids"] = staged_case_module_ids
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
