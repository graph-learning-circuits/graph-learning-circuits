#!/usr/bin/env python3
"""Clone the pinned external research repositories into ``submodules/``.

A git checkout restores them with ``git submodule update --init --recursive``.
An extracted archive cannot: a submodule is a pointer, a pointer carries no file content into an archive, and the extracted tree holds none of the git metadata that command reads.
This script restores the same dependencies at the same commits from the two declarations that ship, using nothing beyond the standard library and the ``git`` executable.

Each path and its URL come from ``.gitmodules``.
The pinned commit for each path comes from ``config/line_graph_log_freeze.json``, the immutable carrier for the study this release reports, so the dependency pins and the reported results are read from one artifact.
``config/line_graph_freeze.json`` carries the same map for the maintained search and is deliberately not consulted, because two sources for one fact have no resolution rule when they disagree.
The two declarations that are consulted must name the same paths, and any disagreement between them stops the run before git is invoked.
None of the nine repositories records a submodule of its own at the commit it is pinned to, so nothing here recurses.

A repository already checked out at its pinned commit is left alone, so a second run changes nothing.
A clone or checkout that fails stops the run and reports which dependency failed; the repositories already in place are kept, and a later run resumes from the rest.

Usage:

    python scripts/fetch_submodules.py --dry-run
    python scripts/fetch_submodules.py
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

# Repository-relative source of the pinned commits, and the field inside it.
# The module docstring records why this file and not the other carrier.
PIN_SOURCE = "config/line_graph_log_freeze.json"
PIN_FIELD = "submodule_pin_map"

# A submodule section header and a key assignment in git's configuration format.
#
# The file is read here rather than handed to ``configparser`` because git
# indents a section body with tabs, and ``configparser`` reads an indented line
# below a key as a continuation of that key's value.
SECTION_HEADER = re.compile(r'^\[submodule\s+"(?P<name>.*)"\]$')
KEY_ASSIGNMENT = re.compile(r"^(?P<key>[A-Za-z][A-Za-z0-9-]*)\s*=\s*(?P<value>.*)$")

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")

# What a dependency needs before it is present at its pinned commit.
PRESENT = "present"
CHECKOUT = "checkout"
CLONE = "clone"


class FetchError(Exception):
    """A condition that stops the run rather than leaving a partial dependency."""


@dataclass(frozen=True)
class Submodule:
    """One declared dependency: where it goes, where it comes from, and at which commit."""

    path: str
    url: str
    pin: str


@dataclass(frozen=True)
class Step:
    """What one dependency needs, decided before anything is written."""

    submodule: Submodule
    action: str
    description: str


def query_git(arguments: list[str]) -> subprocess.CompletedProcess:
    """Run git and keep its output, for the commands whose output is read."""

    return subprocess.run(
        ["git", *arguments], capture_output=True, text=True, check=False
    )


def invoke_git(arguments: list[str]) -> int:
    """Run git with its output going to this process's own, and return its exit code.

    Cloning is the slow part of this script, and git reports its own progress
    and its own diagnosis of a failure. Both belong on screen as they happen.
    """

    return subprocess.run(["git", *arguments], check=False).returncode


def require_git() -> None:
    """Confirm git runs, so a missing executable is one message and not a traceback."""

    try:
        result = query_git(["--version"])
    except OSError as exc:
        raise FetchError(f"git could not be run: {exc}") from exc
    if result.returncode != 0:
        raise FetchError(
            f"git could not be run: git --version exited {result.returncode}"
        )


def find_repository_root(start: Path) -> Path:
    """Walk up from ``start`` to the directory holding ``.gitmodules``.

    Resolution stays inside the standard library because this script runs before
    the environment exists and before any dependency is on disk.
    """

    for candidate in (start, *start.parents):
        if (candidate / ".gitmodules").is_file():
            return candidate
    raise FetchError(f"no .gitmodules in {start} or any directory above it")


def parse_gitmodules(text: str) -> dict[str, str]:
    """Map each declared submodule path to the URL it is cloned from."""

    sections: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(";"):
            continue
        header = SECTION_HEADER.match(stripped)
        if header is not None:
            current = {"name": header.group("name")}
            sections.append(current)
            continue
        if stripped.startswith("["):
            # A section of some other kind; its keys belong to nothing here.
            current = None
            continue
        assignment = KEY_ASSIGNMENT.match(stripped)
        if assignment is None:
            raise FetchError(
                f".gitmodules line {number} is neither a section header nor a "
                f"key assignment: {stripped!r}"
            )
        if current is not None:
            current[assignment.group("key").lower()] = assignment.group("value").strip()

    urls: dict[str, str] = {}
    for section in sections:
        name = section["name"]
        for key in ("path", "url"):
            if not section.get(key):
                raise FetchError(f'.gitmodules section "{name}" declares no {key}')
        path = section["path"]
        if path in urls:
            raise FetchError(f".gitmodules declares {path} more than once")
        urls[path] = section["url"]
    if not urls:
        raise FetchError(".gitmodules declares no submodules")
    return urls


def read_gitmodules(root: Path) -> dict[str, str]:
    """Read and parse the repository's ``.gitmodules``."""

    try:
        text = (root / ".gitmodules").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise FetchError(f".gitmodules could not be read: {exc}") from exc
    return parse_gitmodules(text)


def read_pin_map(root: Path) -> dict[str, str]:
    """Map each pinned submodule path to its commit, from the freeze carrier."""

    try:
        payload = json.loads((root / PIN_SOURCE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise FetchError(f"{PIN_SOURCE} could not be read: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise FetchError(f"{PIN_SOURCE} is not valid JSON: {exc}") from exc

    entries = payload.get(PIN_FIELD) if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not entries:
        raise FetchError(f"{PIN_SOURCE} carries no {PIN_FIELD} entries")

    pins: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("path"):
            raise FetchError(f"{PIN_SOURCE}: a {PIN_FIELD} entry declares no path")
        path = str(entry["path"])
        pin = str(entry.get("gitlink", ""))
        if not FULL_COMMIT.match(pin):
            raise FetchError(
                f"{PIN_SOURCE}: {path} is pinned to {pin!r}, which is not a "
                "full 40-character commit hash"
            )
        if path in pins:
            raise FetchError(f"{PIN_SOURCE} pins {path} more than once")
        pins[path] = pin
    return pins


def resolve_submodules(urls: dict[str, str], pins: dict[str, str]) -> tuple[Submodule, ...]:
    """Join the two declarations, requiring them to name the same paths."""

    problems = [
        f"{path} is pinned in {PIN_SOURCE} but not declared in .gitmodules"
        for path in sorted(set(pins) - set(urls))
    ]
    problems += [
        f"{path} is declared in .gitmodules but not pinned in {PIN_SOURCE}"
        for path in sorted(set(urls) - set(pins))
    ]
    if problems:
        raise FetchError(
            ".gitmodules and "
            + PIN_SOURCE
            + " disagree:\n  "
            + "\n  ".join(problems)
        )
    return tuple(
        Submodule(path=path, url=urls[path], pin=pins[path]) for path in sorted(urls)
    )


def head_commit(root: Path, submodule: Submodule) -> str | None:
    """The commit checked out at the dependency's path, or None where no clone is."""

    directory = root / submodule.path
    if not (directory / ".git").exists():
        return None
    result = query_git(["-C", str(directory), "rev-parse", "HEAD"])
    if result.returncode != 0:
        raise FetchError(
            f"{submodule.path} holds git metadata but no commit: "
            f"{result.stderr.strip()}"
        )
    return result.stdout.strip()


def plan_step(root: Path, submodule: Submodule) -> Step:
    """Decide what one dependency needs, writing nothing."""

    directory = root / submodule.path
    if directory.exists() and not directory.is_dir():
        raise FetchError(
            f"{submodule.path} is a file, so the pinned repository cannot go there"
        )

    head = head_commit(root, submodule)
    if head == submodule.pin:
        return Step(
            submodule=submodule,
            action=PRESENT,
            description=f"{submodule.path}: already at {submodule.pin}",
        )
    if head is not None:
        return Step(
            submodule=submodule,
            action=CHECKOUT,
            description=(
                f"{submodule.path}: check out {submodule.pin} in the existing "
                f"clone, which is at {head}"
            ),
        )
    if directory.is_dir() and any(directory.iterdir()):
        raise FetchError(
            f"{submodule.path} holds files but no git metadata, and cloning over "
            "content this script did not write is refused"
        )
    return Step(
        submodule=submodule,
        action=CLONE,
        description=f"{submodule.path}: clone {submodule.url} at {submodule.pin}",
    )


def apply_step(root: Path, step: Step) -> None:
    """Bring one dependency to its pinned commit, or raise naming it."""

    if step.action == PRESENT:
        return

    submodule = step.submodule
    directory = root / submodule.path
    if step.action == CLONE:
        directory.parent.mkdir(parents=True, exist_ok=True)
        code = invoke_git(["clone", submodule.url, str(directory)])
        if code != 0:
            raise FetchError(
                f"{submodule.path}: cloning {submodule.url} failed with exit "
                f"code {code}, and git reported the reason above"
            )

    code = invoke_git(["-C", str(directory), "checkout", "--detach", submodule.pin])
    if code != 0:
        raise FetchError(
            f"{submodule.path}: checking out {submodule.pin} failed with exit "
            f"code {code}, and git reported the reason above"
        )

    reached = head_commit(root, submodule)
    if reached != submodule.pin:
        raise FetchError(
            f"{submodule.path}: git reported success but the path holds "
            f"{reached}, not {submodule.pin}"
        )


def summarize(steps: list[Step]) -> str:
    """One line counting the dependencies by what each of them needed."""

    counted = [
        (sum(1 for step in steps if step.action == CLONE), "cloned"),
        (sum(1 for step in steps if step.action == CHECKOUT), "checked out in place"),
        (sum(1 for step in steps if step.action == PRESENT), "already present"),
    ]
    parts = [f"{count} {label}" for count, label in counted if count]
    noun = "repository" if len(steps) == 1 else "repositories"
    return f"{len(steps)} pinned {noun} present: " + ", ".join(parts)


def run(root: Path, dry_run: bool = False) -> int:
    """Plan every dependency, then apply the plan unless this is a dry run."""

    steps: list[Step] = []
    try:
        # The declarations are checked first, so a disagreement between them is
        # reported on a machine that has no git at all.
        submodules = resolve_submodules(read_gitmodules(root), read_pin_map(root))
        require_git()
        print(f"Repository root: {root}")
        print(f"Pinned commits: {PIN_SOURCE}")
        for submodule in submodules:
            steps.append(plan_step(root, submodule))
    except FetchError as exc:
        print(f"error: {exc}")
        return 1

    for step in steps:
        print(step.description)

    if dry_run:
        print("--dry-run wrote nothing")
        return 0

    for index, step in enumerate(steps):
        try:
            apply_step(root, step)
        except FetchError as exc:
            print(f"error: {exc}")
            remaining = len(steps) - index - 1
            print(f"stopped at the first failure, with {remaining} not attempted")
            return 1

    print(summarize(steps))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what each dependency needs and write nothing.",
    )
    args = parser.parse_args(argv)
    try:
        root = find_repository_root(Path(__file__).resolve().parent)
    except FetchError as exc:
        print(f"error: {exc}")
        return 1
    return run(root, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
