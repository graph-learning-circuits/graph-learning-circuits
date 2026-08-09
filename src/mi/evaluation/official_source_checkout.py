"""Observed whole-checkout provenance for official InterpBench execution."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
from typing import Callable, Mapping

from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS,
)


def git_text(root: Path, *args: str) -> str:
    """Run one Git query in a repository and return stripped stdout."""
    result = subprocess.run(
        ["git", "-c", f"safe.directory={root}", *args],
        cwd=root,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout.strip()


def official_dependency_worktree_provenance(
    repo_root: Path,
    *,
    git_query: Callable[..., str] = git_text,
) -> dict[str, dict[str, object]]:
    """Observe every official dependency at its exact clean gitlink."""
    provenance: dict[str, dict[str, object]] = {}
    for (
        relative_path,
        expected_gitlink,
    ) in OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS.items():
        worktree = repo_root / relative_path
        try:
            raw_gitlink = git_query(
                repo_root,
                "ls-tree",
                "HEAD",
                "--",
                relative_path,
            )
            fields = raw_gitlink.split()
            if (
                len(fields) != 4
                or fields[0] != "160000"
                or fields[1] != "commit"
                or fields[2] != expected_gitlink
                or fields[3] != relative_path
            ):
                raise ValueError("unexpected superproject gitlink")
            checkout_commit = git_query(worktree, "rev-parse", "HEAD")
            dirty = bool(
                git_query(
                    worktree,
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=all",
                    "--ignore-submodules=none",
                )
            )
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            raise ValueError(
                f"Official InterpBench dependency {relative_path!r} is not an "
                "initialized worktree at its pinned gitlink."
            ) from error
        if checkout_commit != expected_gitlink or dirty:
            raise ValueError(
                f"Official InterpBench dependency {relative_path!r} is not a clean "
                "worktree at its pinned gitlink."
            )
        provenance[relative_path] = {
            "gitlink": expected_gitlink,
            "checkout_commit": checkout_commit,
            "dirty": False,
            "initialized": True,
        }
    return provenance


def build_official_source_checkout_provenance(
    repo_root: Path,
    *,
    base_source_checkout: Callable[[Path], Mapping[str, object]],
    git_query: Callable[..., str] = git_text,
) -> dict[str, object]:
    """Capture the complete observed source identity for official execution."""
    repo_root = repo_root.resolve()
    provenance = dict(base_source_checkout(repo_root))
    git = provenance.get("git")
    if not isinstance(git, Mapping):
        raise ValueError("Official InterpBench source provenance lacks git state.")
    whole_status = git_query(
        repo_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--ignore-submodules=none",
    )
    provenance["git"] = {
        **dict(git),
        "dirty": bool(whole_status),
        "status_porcelain_sha256": hashlib.sha256(
            whole_status.encode("utf-8")
        ).hexdigest(),
        "worktree_scope": "whole_superproject",
        "untracked_files": "all",
    }
    provenance["official_interpbench_dependency_worktrees"] = (
        official_dependency_worktree_provenance(
            repo_root,
            git_query=git_query,
        )
    )
    return provenance


__all__ = [
    "build_official_source_checkout_provenance",
    "git_text",
    "official_dependency_worktree_provenance",
]
