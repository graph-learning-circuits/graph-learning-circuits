"""Create a path-safe checksum lock for archived result artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from mi.artifact_lock import build_artifact_lock_payload, write_artifact_lock


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an artifact-lock JSON file from files under one root."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--artifact-set", required=True)
    parser.add_argument("--root-name", default=None)
    parser.add_argument(
        "--include",
        action="append",
        default=None,
        help="Relative file or directory to lock. Repeat to add paths. Defaults to the root.",
    )
    parser.add_argument(
        "--metadata",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Path-free string metadata to record in the lock.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def parse_metadata(items: list[str] | tuple[str, ...]) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for item in items:
        key, separator, value = str(item).partition("=")
        if not separator or not key:
            raise ValueError(f"Metadata entries must have KEY=VALUE form, got {item!r}.")
        metadata[key] = value
    return metadata


def main() -> None:
    args = parse_args()
    output_path = args.output.resolve()
    payload = build_artifact_lock_payload(
        args.root,
        artifact_set=args.artifact_set,
        root_name=args.root_name,
        include_paths=args.include,
        exclude_paths=(output_path,),
        metadata=parse_metadata(tuple(args.metadata or ())),
    )
    write_artifact_lock(output_path, payload)
    print(f"Wrote artifact lock to {output_path}")


if __name__ == "__main__":
    main()
