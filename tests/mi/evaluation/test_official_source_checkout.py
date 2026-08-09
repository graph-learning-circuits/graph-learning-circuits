from __future__ import annotations

from pathlib import Path

import pytest

from mi.evaluation.interpbench_runtime_contract import (
    OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS,
    require_clean_official_source_checkout,
)
from mi.evaluation.official_source_checkout import (
    build_official_source_checkout_provenance,
    official_dependency_worktree_provenance,
)


def _base_source_checkout(_root: Path) -> dict[str, object]:
    return {
        "git": {
            "available": True,
            "commit": "a" * 40,
            "branch": "test",
            "dirty": False,
            "submodule_status_available": True,
        },
        "source_tree_digest": {"sha256": "b" * 64},
    }


def _fake_git_query(repo_root: Path, *, dirty_path: str | None = None):
    dependency_roots = {
        (repo_root / path).resolve(): (path, gitlink)
        for path, gitlink in OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS.items()
    }

    def query(root: Path, *args: str) -> str:
        root = root.resolve()
        if root == repo_root.resolve() and args[0] == "ls-tree":
            relative_path = args[-1]
            return (
                "160000 commit "
                f"{OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS[relative_path]}\t"
                f"{relative_path}"
            )
        if root == repo_root.resolve() and args[0] == "status":
            return ""
        relative_path, gitlink = dependency_roots[root]
        if args[:2] == ("rev-parse", "HEAD"):
            return gitlink
        if args[0] == "status":
            return "?? shadow.py" if relative_path == dirty_path else ""
        raise AssertionError(f"Unexpected Git query at {root}: {args}")

    return query


def test_observed_official_source_checkout_covers_whole_tree_and_exact_pins(
    tmp_path: Path,
) -> None:
    observed = build_official_source_checkout_provenance(
        tmp_path,
        base_source_checkout=_base_source_checkout,
        git_query=_fake_git_query(tmp_path),
    )

    require_clean_official_source_checkout(
        observed,
        context="test official source",
    )
    assert observed["git"]["worktree_scope"] == "whole_superproject"
    assert observed["git"]["untracked_files"] == "all"
    assert set(observed["official_interpbench_dependency_worktrees"]) == set(
        OFFICIAL_INTERPBENCH_DEPENDENCY_GITLINKS
    )


def test_observed_official_dependency_checkout_rejects_shadow_files(
    tmp_path: Path,
) -> None:
    dirty_path = "submodules/interpbench"
    with pytest.raises(ValueError, match="not a clean worktree"):
        official_dependency_worktree_provenance(
            tmp_path,
            git_query=_fake_git_query(tmp_path, dirty_path=dirty_path),
        )
