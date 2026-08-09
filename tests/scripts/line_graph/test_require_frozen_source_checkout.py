"""The frozen-checkout launch gate in ``scripts/line_graph/utils.py``.

The gate is driven through monkeypatched git seams, ``_git_text`` and ``_git_stdout``, so
no real repository is needed and each of the five invariants can fail on its own rather
than only in combination.
"""

from __future__ import annotations

import hashlib
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.line_graph import utils as line_graph_utils
from scripts.line_graph.utils import (
    FrozenSourceCheckoutError,
    require_frozen_source_checkout,
)


# A placeholder frozen top-level commit: 40 hex in the form the gate validates,
# built from one repeated two-character block so it names no real object. The
# gate compares HEAD to this value; tests supply a matching fake HEAD.
FROZEN_COMMIT = "2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b"

# The 9-entry submodule pin map recorded at the frozen tip: 9 runtime "code"
# submodules that must be initialized at launch, and no "scientific" submodule.
# This release tree carries no prose or manuscript submodule, so the frozen
# split is 9 = 9 code + 0 scientific and the gate's scientific branch is
# unreachable here; see
# ``test_frozen_topology_declares_no_scientific_submodules``.
CANONICAL_SUBMODULE_PIN_MAP: list[dict[str, str]] = [
    {"path": "submodules/acdc", "gitlink": "78560d76a2b70010f0d55be27828b190adbb5b81", "kind": "code"},
    {"path": "submodules/auto-circuit", "gitlink": "0b74956bbe472cf961deb8ae0ef574f725daca96", "kind": "code"},
    {"path": "submodules/dagformer", "gitlink": "a8be0672eb09f5cfc31677d644b584474011ff7e", "kind": "code"},
    {"path": "submodules/iit", "gitlink": "ed44cbfa255b543bb2d4da3d193ae97c9715c4f7", "kind": "code"},
    {"path": "submodules/interpbench", "gitlink": "220791e4a9cd29957ed5edfa445e7c09152d7298", "kind": "code"},
    {"path": "submodules/mib-circuit-track", "gitlink": "c18eb530f6443769405de309ea73e675d0826742", "kind": "code"},
    {"path": "submodules/tabpfn", "gitlink": "6f438d1b4f52f9576f15bfc6fad11284c60712eb", "kind": "code"},
    {"path": "submodules/tracr", "gitlink": "98f4910e3966805c83d80eb087c7a4e3328171c6", "kind": "code"},
    {"path": "submodules/tracrbench", "gitlink": "48abdd9749b568af1015bcee72ff19140063cc5e", "kind": "code"},
]


def _install_fake_git(
    monkeypatch,
    *,
    head_commit: str = FROZEN_COMMIT,
    pin_map: list[dict[str, str]] = CANONICAL_SUBMODULE_PIN_MAP,
    dirty: bool = False,
    uninitialized_code_paths: tuple[str, ...] = (),
    gitlink_overrides: dict[str, str] | None = None,
    missing_gitlink_paths: tuple[str, ...] = (),
) -> None:
    """Patch the git seams to model a frozen checkout with optional violations.

    ``git submodule status`` is only ever expected for ``code`` submodules; a
    query for any other kind fails the test, so the gate can never quietly turn
    a non-code pin into an initialization requirement.
    """
    gitlinks = {entry["path"]: entry["gitlink"] for entry in pin_map}
    if gitlink_overrides:
        gitlinks.update(gitlink_overrides)
    kinds = {entry["path"]: entry["kind"] for entry in pin_map}
    uninitialized = set(uninitialized_code_paths)
    missing = set(missing_gitlink_paths)

    def _fake_text(root, *args):
        if args == ("rev-parse", "HEAD"):
            return head_commit
        if args == ("status", "--porcelain=v1", "--ignore-submodules=none"):
            return "?? untracked.txt" if dirty else ""
        raise AssertionError(f"unexpected _git_text args: {args}")

    def _fake_stdout(root, *args):
        if args[:2] == ("ls-tree", "HEAD"):
            path = args[-1]
            if path in missing:
                return ""
            sha = gitlinks.get(path)
            if sha is None:
                return ""
            return f"160000 commit {sha}\t{path}\n"
        if args[:2] == ("submodule", "status"):
            path = args[-1]
            assert kinds.get(path) == "code", (
                f"gate must not query submodule status for non-code path {path!r}"
            )
            sha = gitlinks.get(path, "0" * 40)
            lead = "-" if path in uninitialized else " "
            return f"{lead}{sha} {path}\n"
        raise AssertionError(f"unexpected _git_stdout args: {args}")

    monkeypatch.setattr(line_graph_utils, "_git_text", _fake_text)
    monkeypatch.setattr(line_graph_utils, "_git_stdout", _fake_stdout)


def _pinned_gitlink(path: str) -> str:
    return next(
        entry["gitlink"] for entry in CANONICAL_SUBMODULE_PIN_MAP if entry["path"] == path
    )


# --------------------------------------------------------------------------- #
# End-to-end pass path.
# --------------------------------------------------------------------------- #


def test_passes_on_valid_frozen_checkout_with_digest(monkeypatch, tmp_path):
    _install_fake_git(monkeypatch)
    contract = tmp_path / "line_graph_freeze.json"
    contract.write_bytes(b'{"submodule_pin_map": []}')
    digest = hashlib.sha256(contract.read_bytes()).hexdigest()

    require_frozen_source_checkout(
        root=tmp_path,
        frozen_commit=FROZEN_COMMIT,
        submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
        expected_manifest_digest=digest,
        freeze_contract_path=contract,
    )


def test_passes_without_digest_when_not_requested(monkeypatch, tmp_path):
    _install_fake_git(monkeypatch)

    require_frozen_source_checkout(
        root=tmp_path,
        frozen_commit=FROZEN_COMMIT.upper(),
        submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
    )


def test_frozen_topology_declares_no_scientific_submodules():
    # The frozen topology of this release tree is 9 = 9 code + 0 scientific, so
    # every pinned submodule must be initialized at launch and the gate's
    # "scientific" relaxation (gitlink pinned, initialization not required) has
    # no member to apply to. Guarding the empty split here is what keeps that
    # relaxation from being reintroduced silently: re-adding a scientific
    # submodule fails this test and forces the accompanying cases -- an
    # uninitialized scientific pin passing, and a scientific pin relabeled
    # "code" being rejected -- to be restored alongside it.
    assert line_graph_utils._FROZEN_SUBMODULE_PIN_COUNT == 9
    assert line_graph_utils._FROZEN_CODE_SUBMODULE_PIN_COUNT == 9
    assert line_graph_utils._FROZEN_SCIENTIFIC_SUBMODULE_PIN_COUNT == 0
    assert set(line_graph_utils.FROZEN_SUBMODULE_KIND_BY_PATH.values()) == {
        line_graph_utils.SUBMODULE_KIND_CODE
    }
    assert [entry["path"] for entry in CANONICAL_SUBMODULE_PIN_MAP] == sorted(
        line_graph_utils.FROZEN_SUBMODULE_KIND_BY_PATH
    )


# --------------------------------------------------------------------------- #
# Rejection paths, one invariant at a time.
# --------------------------------------------------------------------------- #


def test_rejects_wrong_head_naming_both_commits(monkeypatch, tmp_path):
    wrong_head = "a" * 40
    _install_fake_git(monkeypatch, head_commit=wrong_head)

    with pytest.raises(FrozenSourceCheckoutError) as excinfo:
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
        )
    message = str(excinfo.value)
    assert wrong_head in message
    assert FROZEN_COMMIT in message


def test_rejects_dirty_working_tree(monkeypatch, tmp_path):
    _install_fake_git(monkeypatch, dirty=True)

    with pytest.raises(FrozenSourceCheckoutError, match="not clean"):
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
        )


def test_rejects_submodule_gitlink_drift(monkeypatch, tmp_path):
    drifted = "b" * 40
    _install_fake_git(
        monkeypatch,
        gitlink_overrides={"submodules/tabpfn": drifted},
    )

    with pytest.raises(FrozenSourceCheckoutError) as excinfo:
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
        )
    message = str(excinfo.value)
    assert "submodules/tabpfn" in message
    assert drifted in message
    assert _pinned_gitlink("submodules/tabpfn") in message


def test_rejects_missing_submodule_gitlink(monkeypatch, tmp_path):
    _install_fake_git(monkeypatch, missing_gitlink_paths=("submodules/iit",))

    with pytest.raises(
        FrozenSourceCheckoutError, match="Submodule gitlink missing at submodules/iit"
    ):
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
        )


def test_rejects_uninitialized_code_submodule(monkeypatch, tmp_path):
    _install_fake_git(
        monkeypatch,
        uninitialized_code_paths=("submodules/tracr",),
    )

    with pytest.raises(FrozenSourceCheckoutError) as excinfo:
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
        )
    message = str(excinfo.value)
    assert "submodules/tracr" in message
    assert "not initialized" in message


def test_rejects_manifest_digest_mismatch(monkeypatch, tmp_path):
    _install_fake_git(monkeypatch)
    contract = tmp_path / "line_graph_freeze.json"
    contract.write_bytes(b'{"submodule_pin_map": []}')

    with pytest.raises(FrozenSourceCheckoutError, match="digest mismatch"):
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
            expected_manifest_digest="0" * 64,
            freeze_contract_path=contract,
        )


def test_rejects_missing_freeze_contract_file_for_digest(monkeypatch, tmp_path):
    _install_fake_git(monkeypatch)

    with pytest.raises(FrozenSourceCheckoutError, match="Freeze contract file is missing"):
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
            expected_manifest_digest="0" * 64,
            freeze_contract_path=tmp_path / "does_not_exist.json",
        )


def test_rejects_digest_request_without_contract_path(monkeypatch, tmp_path):
    _install_fake_git(monkeypatch)

    with pytest.raises(FrozenSourceCheckoutError, match="without a freeze_contract_path"):
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
            expected_manifest_digest="0" * 64,
        )


def test_rejects_non_hex_frozen_commit(monkeypatch, tmp_path):
    # Fails fast before any git call; no fake-git installed.
    with pytest.raises(FrozenSourceCheckoutError, match="frozen_commit must be a full 40-hex"):
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit="not-a-sha",
            submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP,
        )


def test_rejects_wrong_pin_map_count(monkeypatch, tmp_path):
    _install_fake_git(monkeypatch)

    with pytest.raises(FrozenSourceCheckoutError, match="exactly 9 entries"):
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=CANONICAL_SUBMODULE_PIN_MAP[:-1],
        )


def _mutate(index: int, **changes: object) -> list[dict[str, object]]:
    mutated = deepcopy(CANONICAL_SUBMODULE_PIN_MAP)
    mutated[index].update(changes)
    return mutated


def _drop_key(index: int, key: str) -> list[object]:
    mutated = deepcopy(CANONICAL_SUBMODULE_PIN_MAP)
    del mutated[index][key]
    return mutated


def _duplicate_first_path() -> list[dict[str, str]]:
    mutated = deepcopy(CANONICAL_SUBMODULE_PIN_MAP)
    mutated[1]["path"] = mutated[0]["path"]
    return mutated


def _replace_with_non_mapping(index: int) -> list[object]:
    mutated: list[object] = deepcopy(CANONICAL_SUBMODULE_PIN_MAP)
    mutated[index] = ["not", "a", "mapping"]
    return mutated


@pytest.mark.parametrize(
    "pin_map, match",
    [
        (_mutate(0, gitlink="zz"), "non-40-hex gitlink"),
        (_mutate(0, kind="other"), "unknown kind"),
        (_duplicate_first_path(), "duplicate path"),
        (_drop_key(0, "gitlink"), "missing keys"),
        (_replace_with_non_mapping(0), "must be a mapping"),
    ],
)
def test_rejects_malformed_pin_entry(monkeypatch, tmp_path, pin_map, match):
    _install_fake_git(monkeypatch)

    with pytest.raises(FrozenSourceCheckoutError, match=match):
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=pin_map,
        )


def _relabeled_pin_map(path: str, kind: str) -> list[dict[str, str]]:
    mutated = deepcopy(CANONICAL_SUBMODULE_PIN_MAP)
    for entry in mutated:
        if entry["path"] == path:
            entry["kind"] = kind
    return mutated


def test_rejects_code_submodule_relabeled_scientific(monkeypatch, tmp_path):
    # The relabel attack: a contract that labels a runtime submodule
    # "scientific" would otherwise skip the initialization requirement (check 4)
    # for that submodule. The gate must re-derive the kind from the path and
    # reject the relabel outright, even though the gitlinks all match and the
    # relabeled submodule is uninitialized. With no scientific submodule in the
    # frozen topology this is the only observable relabel direction, and it is
    # also the only one that can weaken the gate.
    tracr_relabeled = _relabeled_pin_map("submodules/tracr", "scientific")
    _install_fake_git(
        monkeypatch,
        pin_map=tracr_relabeled,
        uninitialized_code_paths=("submodules/tracr",),
    )

    with pytest.raises(
        FrozenSourceCheckoutError, match="canonical path classification"
    ) as excinfo:
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=tracr_relabeled,
        )
    assert "submodules/tracr" in str(excinfo.value)


def test_rejects_non_canonical_path_set(monkeypatch, tmp_path):
    # A 9-entry map whose path set is not exactly the canonical frozen paths
    # (here an unknown code path replacing a pinned one) must be rejected on
    # the exact-membership check before any per-path git query.
    mutated = deepcopy(CANONICAL_SUBMODULE_PIN_MAP)
    for entry in mutated:
        if entry["path"] == "submodules/mib-circuit-track":
            entry["path"] = "submodules/extra-dependency"
            entry["kind"] = "code"
    _install_fake_git(monkeypatch, pin_map=mutated)

    with pytest.raises(
        FrozenSourceCheckoutError, match="not a canonical frozen submodule path"
    ):
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=mutated,
        )


def test_rejects_alias_substitution_attack(monkeypatch, tmp_path):
    # The alias-substitution attack: git accepts path aliases (a leading "./",
    # doubled slashes) for the same tree entry, so a map that replaces one
    # runtime submodule's entry with an alias of ANOTHER submodule keeps 9
    # raw-unique paths and a valid-looking 9/0 kind split while dropping the
    # replaced submodule (here tracr) from the initialization check entirely.
    # The exact canonical-path membership check must reject the alias outright,
    # even though every gitlink value matches a real pin.
    mutated = deepcopy(CANONICAL_SUBMODULE_PIN_MAP)
    for entry in mutated:
        if entry["path"] == "submodules/tracr":
            entry["path"] = "./submodules/auto-circuit"
            entry["gitlink"] = _pinned_gitlink("submodules/auto-circuit")
    _install_fake_git(
        monkeypatch,
        pin_map=mutated,
        uninitialized_code_paths=("submodules/tracr",),
    )

    with pytest.raises(
        FrozenSourceCheckoutError, match="not a canonical frozen submodule path"
    ) as excinfo:
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=mutated,
        )
    assert "./submodules/auto-circuit" in str(excinfo.value)


@pytest.mark.parametrize(
    "alias",
    [
        "./submodules/auto-circuit",
        "submodules//auto-circuit",
        "submodules\\auto-circuit",
        "SUBMODULES/AUTO-CIRCUIT",
        "submodules/auto-circuit/",
        " submodules/auto-circuit",
        "submodules/auto-circuit ",
    ],
)
def test_rejects_non_canonical_path_spelling(monkeypatch, tmp_path, alias):
    # Every non-canonical spelling of a real submodule path must be rejected
    # rather than silently normalized (no stripping, no alias resolution).
    mutated = deepcopy(CANONICAL_SUBMODULE_PIN_MAP)
    for entry in mutated:
        if entry["path"] == "submodules/auto-circuit":
            entry["path"] = alias
    _install_fake_git(monkeypatch, pin_map=mutated)

    with pytest.raises(
        FrozenSourceCheckoutError, match="not a canonical frozen submodule path"
    ):
        require_frozen_source_checkout(
            root=tmp_path,
            frozen_commit=FROZEN_COMMIT,
            submodule_pin_map=mutated,
        )


# --------------------------------------------------------------------------- #
# Parse helpers (exercise real git-output parsing).
# --------------------------------------------------------------------------- #


def test_ls_tree_gitlink_parses_gitlink_row(monkeypatch):
    def _fake_stdout(root, *args):
        assert args == ("ls-tree", "HEAD", "--", "submodules/tabpfn")
        return "160000 commit 6f438d1b4f52f9576f15bfc6fad11284c60712eb\tsubmodules/tabpfn\n"

    monkeypatch.setattr(line_graph_utils, "_git_stdout", _fake_stdout)

    assert (
        line_graph_utils._git_ls_tree_gitlink(Path("."), "submodules/tabpfn")
        == "6f438d1b4f52f9576f15bfc6fad11284c60712eb"
    )


@pytest.mark.parametrize(
    "output",
    [
        "",
        "100644 blob 6f438d1b4f52f9576f15bfc6fad11284c60712eb\tsubmodules/tabpfn/setup.py\n",
    ],
)
def test_ls_tree_gitlink_returns_none_for_non_gitlink(monkeypatch, output):
    monkeypatch.setattr(line_graph_utils, "_git_stdout", lambda root, *args: output)

    assert line_graph_utils._git_ls_tree_gitlink(Path("."), "submodules/tabpfn") is None


def test_ls_tree_gitlink_returns_none_for_entry_path_mismatch(monkeypatch):
    # Git resolves pathspec aliases to the canonical entry, so a query for one
    # path can yield a gitlink row for a DIFFERENT entry. The parser must
    # verify the entry path in git's output equals the requested path exactly,
    # otherwise an alias query would return another submodule's gitlink.
    output = (
        "160000 commit 0b74956bbe472cf961deb8ae0ef574f725daca96"
        "\tsubmodules/auto-circuit\n"
    )
    monkeypatch.setattr(line_graph_utils, "_git_stdout", lambda root, *args: output)

    assert (
        line_graph_utils._git_ls_tree_gitlink(Path("."), "./submodules/auto-circuit")
        is None
    )
    assert (
        line_graph_utils._git_ls_tree_gitlink(Path("."), "submodules/tracr") is None
    )


@pytest.mark.parametrize(
    "output, expected_state",
    [
        (" 6f438d1b4f52f9576f15bfc6fad11284c60712eb submodules/tabpfn\n", " "),
        ("-6f438d1b4f52f9576f15bfc6fad11284c60712eb submodules/tabpfn\n", "-"),
        ("+6f438d1b4f52f9576f15bfc6fad11284c60712eb submodules/tabpfn\n", "+"),
        ("U6f438d1b4f52f9576f15bfc6fad11284c60712eb submodules/tabpfn\n", "U"),
        ("", None),
    ],
)
def test_submodule_status_state_reads_leading_char(monkeypatch, output, expected_state):
    # The leading space of an initialized submodule must survive: the helper
    # must read raw (unstripped) git output.
    monkeypatch.setattr(line_graph_utils, "_git_stdout", lambda root, *args: output)

    assert (
        line_graph_utils._git_submodule_status_state(Path("."), "submodules/tabpfn")
        == expected_state
    )


@pytest.mark.parametrize(
    "status_output, expected_clean",
    [("", True), (" M scripts/line_graph/utils.py", False), ("?? new.txt", False)],
)
def test_working_tree_is_clean(monkeypatch, status_output, expected_clean):
    monkeypatch.setattr(line_graph_utils, "_git_text", lambda root, *args: status_output)

    assert line_graph_utils._git_working_tree_is_clean(Path(".")) is expected_clean


def test_head_commit_normalizes_case(monkeypatch):
    monkeypatch.setattr(
        line_graph_utils,
        "_git_text",
        lambda root, *args: FROZEN_COMMIT.upper(),
    )

    assert line_graph_utils._git_head_commit(Path(".")) == FROZEN_COMMIT
