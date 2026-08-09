"""Verify a path-safe checksum lock for archived result artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from mi.artifact_lock import load_artifact_lock, verify_artifact_lock


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify an artifact-lock JSON file.")
    parser.add_argument("lock", type=Path)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Artifact root to verify. Defaults to the lock file's parent directory.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Reject files under the root that are not listed in the lock.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lock_path = args.lock.resolve()
    lock = load_artifact_lock(lock_path)
    root = args.root.resolve() if args.root is not None else lock_path.parent
    ignore_paths = (lock_path,) if _is_under_root(lock_path, root) else ()
    verify_artifact_lock(
        lock,
        root,
        strict=bool(args.strict),
        ignore_paths=ignore_paths,
    )
    print(f"Verified artifact lock {lock_path}")


def _is_under_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    main()
