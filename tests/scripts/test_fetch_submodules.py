"""The submodule fetcher, covered on the plan it derives and the failures it refuses to pass.

This script runs before the environment exists, on a tree extracted from an archive, and a
reader has no way to tell a dependency that landed at the wrong commit from one that landed
at the right one.
Every case below therefore fixes either what the plan says or what stops the run, and the
ones that clone do so from a repository created in the test's own temporary directory rather
than over the network.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import fetch_submodules
from scripts.fetch_submodules import (
    FetchError,
    find_repository_root,
    parse_gitmodules,
    read_gitmodules,
    read_pin_map,
    resolve_submodules,
    run,
)

needs_git = pytest.mark.skipif(
    shutil.which("git") is None, reason="the fetcher drives the git executable"
)

MISSING_COMMIT = "0" * 40


def _git(arguments: list[str], cwd: Path) -> None:
    subprocess.run(
        ["git", *arguments], cwd=cwd, check=True, capture_output=True, text=True
    )


def _head(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _make_source_repo(path: Path) -> tuple[str, str]:
    """Create a repository with two commits and return them oldest first."""

    path.mkdir(parents=True, exist_ok=True)
    _git(["-c", "init.defaultBranch=main", "init"], cwd=path)
    _git(["config", "user.email", "tests@example.invalid"], cwd=path)
    _git(["config", "user.name", "Tests"], cwd=path)
    commits = []
    for name in ("first", "second"):
        (path / f"{name}.txt").write_text(f"{name}\n", encoding="utf-8")
        _git(["add", f"{name}.txt"], cwd=path)
        _git(["-c", "commit.gpgsign=false", "commit", "-m", name], cwd=path)
        commits.append(_head(path))
    return commits[0], commits[1]


def _write_declarations(
    root: Path,
    declared: list[tuple[str, str]],
    pinned: list[tuple[str, str]],
) -> None:
    """Write a ``.gitmodules`` and a freeze carrier naming the given submodules.

    The section bodies are tab-indented, as git writes them.
    """

    root.mkdir(parents=True, exist_ok=True)
    (root / ".gitmodules").write_text(
        "".join(
            f'[submodule "{path}"]\n\tpath = {path}\n\turl = {url}\n'
            for path, url in declared
        ),
        encoding="utf-8",
    )
    carrier = root / fetch_submodules.PIN_SOURCE
    carrier.parent.mkdir(parents=True, exist_ok=True)
    carrier.write_text(
        json.dumps(
            {
                "description": "carrier fixture",
                fetch_submodules.PIN_FIELD: [
                    {"path": path, "kind": "code", "gitlink": pin}
                    for path, pin in pinned
                ],
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def one_submodule(tmp_path: Path) -> tuple[Path, str, str]:
    """A root declaring one submodule, pinned to the first of the source's two commits."""

    first, second = _make_source_repo(tmp_path / "source")
    root = tmp_path / "root"
    url = (tmp_path / "source").as_posix()
    _write_declarations(
        root, [("submodules/thing", url)], [("submodules/thing", first)]
    )
    return root, first, second


def test_the_plan_joins_each_path_to_its_url_and_its_pin(tmp_path: Path) -> None:
    _write_declarations(
        tmp_path,
        [
            ("submodules/beta", "https://example.invalid/beta.git"),
            ("submodules/alpha", "https://example.invalid/alpha.git"),
        ],
        [("submodules/alpha", "a" * 40), ("submodules/beta", "b" * 40)],
    )

    submodules = resolve_submodules(read_gitmodules(tmp_path), read_pin_map(tmp_path))

    assert [submodule.path for submodule in submodules] == [
        "submodules/alpha",
        "submodules/beta",
    ]
    assert submodules[0].url == "https://example.invalid/alpha.git"
    assert submodules[0].pin == "a" * 40


def test_the_repositorys_own_declarations_parse_and_agree() -> None:
    """The fixtures above are written by this file; the shipped files are not."""
    root = Path(__file__).resolve().parents[2]

    submodules = resolve_submodules(read_gitmodules(root), read_pin_map(root))

    assert submodules
    for submodule in submodules:
        assert submodule.path.startswith("submodules/")
        assert submodule.url
        assert len(submodule.pin) == 40


def test_a_section_body_is_read_whatever_its_indentation() -> None:
    """Git writes tabs, and an indented key is a key rather than the line above continued."""
    text = (
        '[submodule "submodules/thing"]\n\tpath = submodules/thing\n\turl = u\n'
        '[submodule "submodules/other"]\npath = submodules/other\nurl = v\n'
    )

    assert parse_gitmodules(text) == {"submodules/thing": "u", "submodules/other": "v"}


def test_a_section_without_a_url_stops_the_run(tmp_path: Path) -> None:
    (tmp_path / ".gitmodules").write_text(
        '[submodule "submodules/thing"]\n\tpath = submodules/thing\n', encoding="utf-8"
    )

    with pytest.raises(FetchError, match="declares no url"):
        read_gitmodules(tmp_path)


def test_a_pin_that_is_not_a_full_commit_stops_the_run(tmp_path: Path) -> None:
    _write_declarations(
        tmp_path,
        [("submodules/thing", "https://example.invalid/thing.git")],
        [("submodules/thing", "abc1234")],
    )

    with pytest.raises(FetchError, match="submodules/thing is pinned to 'abc1234'"):
        read_pin_map(tmp_path)


def test_a_carrier_without_a_pin_map_stops_the_run(tmp_path: Path) -> None:
    carrier = tmp_path / fetch_submodules.PIN_SOURCE
    carrier.parent.mkdir(parents=True, exist_ok=True)
    carrier.write_text(json.dumps({"description": "carrier fixture"}), encoding="utf-8")

    with pytest.raises(FetchError, match=fetch_submodules.PIN_FIELD):
        read_pin_map(tmp_path)


def test_a_pin_for_an_undeclared_path_stops_the_run(tmp_path: Path) -> None:
    _write_declarations(
        tmp_path,
        [("submodules/thing", "https://example.invalid/thing.git")],
        [("submodules/thing", "a" * 40), ("submodules/ghost", "b" * 40)],
    )

    with pytest.raises(FetchError, match="submodules/ghost is pinned in"):
        resolve_submodules(read_gitmodules(tmp_path), read_pin_map(tmp_path))


def test_a_declared_path_without_a_pin_stops_the_run(tmp_path: Path) -> None:
    _write_declarations(
        tmp_path,
        [
            ("submodules/thing", "https://example.invalid/thing.git"),
            ("submodules/extra", "https://example.invalid/extra.git"),
        ],
        [("submodules/thing", "a" * 40)],
    )

    with pytest.raises(FetchError, match="submodules/extra is declared in"):
        resolve_submodules(read_gitmodules(tmp_path), read_pin_map(tmp_path))


def test_declarations_that_disagree_stop_the_run_before_git_is_invoked(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The disagreement is reported on a machine that has no git at all."""
    _write_declarations(
        tmp_path,
        [("submodules/thing", "https://example.invalid/thing.git")],
        [("submodules/thing", "a" * 40), ("submodules/ghost", "b" * 40)],
    )

    assert run(tmp_path) == 1

    assert "submodules/ghost is pinned in" in capsys.readouterr().out
    assert not (tmp_path / "submodules").exists()


def test_find_repository_root_walks_up_to_the_gitmodules(tmp_path: Path) -> None:
    (tmp_path / ".gitmodules").write_text("", encoding="utf-8")
    nested = tmp_path / "scripts" / "inner"
    nested.mkdir(parents=True)

    assert find_repository_root(nested) == tmp_path


def test_find_repository_root_stops_where_there_is_none(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="no .gitmodules"):
        find_repository_root(tmp_path / "nowhere")


@needs_git
def test_a_dry_run_prints_the_plan_and_writes_nothing(
    one_submodule: tuple[Path, str, str], capsys: pytest.CaptureFixture
) -> None:
    root, first, _ = one_submodule

    assert run(root, dry_run=True) == 0

    output = capsys.readouterr().out
    assert "submodules/thing: clone " in output
    assert first in output
    assert "--dry-run wrote nothing" in output
    assert not (root / "submodules" / "thing").exists()


@needs_git
def test_the_clone_lands_on_the_pin_and_not_the_branch_tip(
    one_submodule: tuple[Path, str, str]
) -> None:
    root, first, second = one_submodule

    assert run(root) == 0

    checkout = root / "submodules" / "thing"
    assert _head(checkout) == first
    assert first != second
    assert (checkout / "first.txt").exists()
    assert not (checkout / "second.txt").exists()


@needs_git
def test_a_fetched_tree_holds_each_pin_where_no_gitlink_can(
    one_submodule: tuple[Path, str, str]
) -> None:
    """The archive-shape half of the freeze-contract pin check reads exactly this.

    A tree with no git metadata of its own records the pins nowhere, so the fetched clone is
    the only thing left that can be compared against the carrier.
    """
    root, _, _ = one_submodule
    assert not (root / ".git").exists()

    assert run(root) == 0

    for path, pin in read_pin_map(root).items():
        assert _head(root / path) == pin


@needs_git
def test_a_populated_checkout_at_the_pin_is_left_alone(
    one_submodule: tuple[Path, str, str], capsys: pytest.CaptureFixture
) -> None:
    """A re-run must not re-clone: that would discard whatever the reader has there."""
    root, first, _ = one_submodule
    assert run(root) == 0
    sentinel = root / "submodules" / "thing" / "untouched.txt"
    sentinel.write_text("kept\n", encoding="utf-8")
    capsys.readouterr()

    assert run(root) == 0

    output = capsys.readouterr().out
    assert f"submodules/thing: already at {first}" in output
    assert "1 already present" in output
    assert sentinel.read_text(encoding="utf-8") == "kept\n"


@needs_git
def test_an_existing_clone_at_another_commit_is_moved_to_the_pin(
    one_submodule: tuple[Path, str, str], capsys: pytest.CaptureFixture
) -> None:
    root, first, second = one_submodule
    assert run(root) == 0
    checkout = root / "submodules" / "thing"
    _git(["checkout", "--detach", second], cwd=checkout)
    capsys.readouterr()

    assert run(root) == 0

    assert _head(checkout) == first
    assert "1 checked out in place" in capsys.readouterr().out


@needs_git
def test_a_pin_the_source_does_not_carry_stops_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The clone succeeds and the checkout cannot: the dependency is named, not the step."""
    _make_source_repo(tmp_path / "source")
    root = tmp_path / "root"
    _write_declarations(
        root,
        [("submodules/thing", (tmp_path / "source").as_posix())],
        [("submodules/thing", MISSING_COMMIT)],
    )

    assert run(root) == 1

    output = capsys.readouterr().out
    assert f"submodules/thing: checking out {MISSING_COMMIT} failed" in output


@needs_git
def test_an_unreachable_url_stops_the_run_naming_the_dependency(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    root = tmp_path / "root"
    _write_declarations(
        root,
        [("submodules/thing", (tmp_path / "absent-source").as_posix())],
        [("submodules/thing", MISSING_COMMIT)],
    )

    assert run(root) == 1

    assert "submodules/thing: cloning " in capsys.readouterr().out


@needs_git
def test_content_without_git_metadata_is_never_cloned_over(
    one_submodule: tuple[Path, str, str], capsys: pytest.CaptureFixture
) -> None:
    root, _, _ = one_submodule
    occupied = root / "submodules" / "thing"
    occupied.mkdir(parents=True)
    (occupied / "readme.txt").write_text("not mine\n", encoding="utf-8")

    assert run(root) == 1

    assert "holds files but no git metadata" in capsys.readouterr().out
    assert (occupied / "readme.txt").read_text(encoding="utf-8") == "not mine\n"


@needs_git
def test_a_failure_stops_the_run_and_reports_what_was_not_attempted(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    first, _ = _make_source_repo(tmp_path / "source")
    root = tmp_path / "root"
    url = (tmp_path / "source").as_posix()
    _write_declarations(
        root,
        [("submodules/alpha", url), ("submodules/beta", url)],
        [("submodules/alpha", MISSING_COMMIT), ("submodules/beta", first)],
    )

    assert run(root) == 1

    output = capsys.readouterr().out
    assert "stopped at the first failure, with 1 not attempted" in output
    assert not (root / "submodules" / "beta").exists()


@needs_git
def test_every_planned_dependency_is_reported_as_present(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    first, _ = _make_source_repo(tmp_path / "source")
    root = tmp_path / "root"
    url = (tmp_path / "source").as_posix()
    _write_declarations(
        root,
        [("submodules/alpha", url), ("submodules/beta", url)],
        [("submodules/alpha", first), ("submodules/beta", first)],
    )

    assert run(root) == 0

    assert "2 pinned repositories present: 2 cloned" in capsys.readouterr().out
    assert _head(root / "submodules" / "alpha") == first
    assert _head(root / "submodules" / "beta") == first
