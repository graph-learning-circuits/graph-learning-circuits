"""Filesystem-safe name sanitization and source-tree hashing for the line-graph scripts."""

import hashlib
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path


def safe_method_name(method: str, for_hpo: bool = False) -> str:
    """Convert a method name into a filesystem-safe identifier.

    ``method`` is the raw name, such as ``"GNN-Act-EP"`` or ``"Edge Pruning"``.
    The default replaces ``-``, spaces, and ``+`` with ``_``.
    With ``for_hpo``, the result is lowercased and only spaces and ``+`` are
    replaced, so ``-`` survives in HPO study names.
    """
    if for_hpo:
        return method.lower().replace(" ", "_").replace("+", "_")
    return method.replace("-", "_").replace(" ", "_").replace("+", "_")


def safe_task_name(task: str) -> str:
    """Convert a task identifier into a filesystem-safe identifier.

    Replaces ``.`` with ``_``, so ``qwen2.5_ioi`` becomes ``qwen2_5_ioi``.
    """
    return task.replace(".", "_")


_SOURCE_TREE_ROOTS = (
    "config",
    "requirements",
    "scripts",
    "src/mi",
    "submodules/acdc",
    "submodules/auto-circuit",
    "submodules/dagformer",
    "submodules/iit",
    "submodules/interpbench",
    "submodules/mib-circuit-track",
    "submodules/tabpfn",
    "submodules/tracr",
    "submodules/tracrbench",
)

_SOURCE_TREE_SUFFIXES = {
    ".cfg",
    ".ini",
    ".json",
    ".py",
    ".pkl",
    ".pt",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}


def _source_tree_digest(root: Path) -> dict[str, object]:
    """Return a stable digest for repo-owned source files used by experiments."""
    digest = hashlib.sha256()
    file_count = 0
    for relative_root in _SOURCE_TREE_ROOTS:
        source_root = root / relative_root
        if not source_root.exists():
            continue
        for path in sorted(source_root.rglob("*")):
            if ".git" in path.parts:
                continue
            if not path.is_file() or path.suffix.lower() not in _SOURCE_TREE_SUFFIXES:
                continue
            try:
                relative_path = path.resolve().relative_to(root).as_posix()
                data = path.read_bytes()
            except OSError:
                continue
            digest.update(relative_path.encode("utf-8"))
            digest.update(b"\0")
            digest.update(data)
            digest.update(b"\0")
            file_count += 1
    return {
        "algorithm": "sha256",
        "paths": list(_SOURCE_TREE_ROOTS),
        "suffixes": sorted(_SOURCE_TREE_SUFFIXES),
        "file_count": file_count,
        "sha256": digest.hexdigest(),
    }


def _git_stdout(root: Path, *args: str) -> str:
    """Run git under a ``safe.directory`` guard and return raw stdout.

    Raw output preserves leading whitespace, which matters when reading the
    leading state character of ``git submodule status`` lines.
    """
    result = subprocess.run(
        ["git", "-c", f"safe.directory={root}", *args],
        cwd=root,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return result.stdout


def _git_text(root: Path, *args: str) -> str:
    """Run git and return whitespace-stripped stdout for single-value queries."""
    return _git_stdout(root, *args).strip()


def _source_checkout_provenance(root: Path) -> dict[str, object]:
    resolved_root = root.resolve()
    try:
        status = _git_text(
            resolved_root,
            "status",
            "--porcelain",
            "--ignore-submodules=none",
            "--",
            *_SOURCE_TREE_ROOTS,
        )
        try:
            submodule_status = _git_text(
                resolved_root,
                "submodule",
                "status",
                "--recursive",
            )
            submodule_status_available = True
            submodule_status_error_type = None
        except Exception as exc:  # pragma: no cover - depends on checkout shape.
            submodule_status = f"<unavailable:{type(exc).__name__}>"
            submodule_status_available = False
            submodule_status_error_type = type(exc).__name__
        git_payload: dict[str, object] = {
            "available": True,
            "commit": _git_text(resolved_root, "rev-parse", "HEAD"),
            "branch": _git_text(resolved_root, "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status),
            "status_porcelain_sha256": hashlib.sha256(
                status.encode("utf-8")
            ).hexdigest(),
            "submodule_status_sha256": hashlib.sha256(
                submodule_status.encode("utf-8")
            ).hexdigest(),
            "submodule_status_available": submodule_status_available,
        }
        if submodule_status_error_type is not None:
            git_payload["submodule_status_error_type"] = submodule_status_error_type
    except Exception as exc:  # pragma: no cover - depends on checkout shape.
        git_payload = {
            "available": False,
            "error_type": type(exc).__name__,
        }
    return {
        "git": git_payload,
        "source_tree_digest": _source_tree_digest(resolved_root),
    }


def _resolve_source_tree_root(root: Path | None) -> Path:
    """Return the absolute repository root to inspect for source provenance."""
    if root is None:
        return Path(__file__).resolve().parents[2]
    return Path(root).resolve()


def build_source_checkout_provenance(root: Path | None = None) -> dict[str, object]:
    """Describe the checkout used to produce an experiment artifact."""
    return _source_checkout_provenance(_resolve_source_tree_root(root))


def canonical_source_checkout_binding(
    provenance: Mapping[str, object],
) -> dict[str, object]:
    """Project source provenance onto branch- and location-independent identity."""
    git = provenance.get("git")
    source_tree_digest = provenance.get("source_tree_digest")
    if not isinstance(git, Mapping) or not isinstance(source_tree_digest, Mapping):
        raise ValueError("Source provenance lacks Git or source-tree identity.")
    required_git_fields = (
        "available",
        "commit",
        "dirty",
        "status_porcelain_sha256",
    )
    if any(field not in git for field in required_git_fields):
        raise ValueError("Source provenance lacks canonical Git identity fields.")
    return {
        "git": {field: git[field] for field in required_git_fields},
        "source_tree_digest": dict(source_tree_digest),
    }


# ---------------------------------------------------------------------------
# Frozen-checkout launch gate.
#
# The once-only canonical HPO launch must run from exactly one immutable state:
# the pinned top-level commit, a fully clean working tree, and the exact pinned
# submodule gitlinks, with every runtime ("code") submodule initialized. The
# frozen commit and the freeze-manifest digest are supplied by the caller from
# an external launch contract, never read from a file inside the frozen commit,
# so a tree can never vouch for itself.
# ---------------------------------------------------------------------------

SUBMODULE_KIND_CODE = "code"
SUBMODULE_KIND_SCIENTIFIC = "scientific"
_FROZEN_SUBMODULE_KINDS = frozenset(
    {SUBMODULE_KIND_CODE, SUBMODULE_KIND_SCIENTIFIC}
)

# The canonical frozen submodule topology: the exact repository-relative path
# spelling of every pinned submodule, mapped to its kind. This constant is the
# single source of truth for the launch gate and the freeze-contract generator.
# The gate requires the contract's path SET to equal these keys exactly and
# rejects any other spelling outright (no normalization), because git itself
# accepts path aliases (a leading "./", doubled slashes) that would otherwise
# let one alias entry impersonate another submodule and drop a runtime
# submodule from the initialization check. Adding or removing a submodule is a
# topology change, and updates this map and the freeze contract in the same
# reviewed commit.
FROZEN_SUBMODULE_KIND_BY_PATH: dict[str, str] = {
    "submodules/acdc": SUBMODULE_KIND_CODE,
    "submodules/auto-circuit": SUBMODULE_KIND_CODE,
    "submodules/dagformer": SUBMODULE_KIND_CODE,
    "submodules/iit": SUBMODULE_KIND_CODE,
    "submodules/interpbench": SUBMODULE_KIND_CODE,
    "submodules/mib-circuit-track": SUBMODULE_KIND_CODE,
    "submodules/tabpfn": SUBMODULE_KIND_CODE,
    "submodules/tracr": SUBMODULE_KIND_CODE,
    "submodules/tracrbench": SUBMODULE_KIND_CODE,
}
_FROZEN_SUBMODULE_PIN_COUNT = 9
_FROZEN_CODE_SUBMODULE_PIN_COUNT = 9
_FROZEN_SCIENTIFIC_SUBMODULE_PIN_COUNT = 0
# The map itself must satisfy the frozen 9 = 9 code + 0 scientific shape.
assert len(FROZEN_SUBMODULE_KIND_BY_PATH) == _FROZEN_SUBMODULE_PIN_COUNT
assert (
    sum(
        1
        for kind in FROZEN_SUBMODULE_KIND_BY_PATH.values()
        if kind == SUBMODULE_KIND_CODE
    )
    == _FROZEN_CODE_SUBMODULE_PIN_COUNT
)
assert (
    sum(
        1
        for kind in FROZEN_SUBMODULE_KIND_BY_PATH.values()
        if kind == SUBMODULE_KIND_SCIENTIFIC
    )
    == _FROZEN_SCIENTIFIC_SUBMODULE_PIN_COUNT
)
_GIT_OBJECT_NAME_HEX_LENGTH = 40
_SHA256_HEX_LENGTH = 64
_SUBMODULE_INITIALIZED_STATE = " "


def classify_submodule_kind(path: str) -> str:
    """Return the canonical kind for one pinned submodule path.

    The classification is an exact lookup in
    :data:`FROZEN_SUBMODULE_KIND_BY_PATH`, so only the canonical path spelling
    is accepted; an unknown or alias spelling (a leading ``./``, doubled or
    trailing slashes, backslashes, case variants) raises rather than being
    normalized silently. The freeze-contract generator records this
    classification and the launch gate re-derives it, so a contract can neither
    relabel a runtime submodule as scientific nor smuggle in an alias entry to
    bypass the initialization requirement.
    """
    kind = FROZEN_SUBMODULE_KIND_BY_PATH.get(path)
    if kind is None:
        raise ValueError(
            f"Submodule path {path!r} is not a canonical frozen submodule path; "
            f"expected one of {sorted(FROZEN_SUBMODULE_KIND_BY_PATH)}."
        )
    return kind


class FrozenSourceCheckoutError(ValueError):
    """Raised when a launch checkout violates the frozen experiment contract.

    The message names the first violated invariant (HEAD identity, working-tree
    cleanliness, a submodule gitlink pin, code-submodule initialization, or the
    freeze-manifest digest) so an operator can see exactly why a frozen launch
    refused to proceed.
    """


def _is_hex_string(value: object, length: int) -> bool:
    """Return True when ``value`` is a hexadecimal string of exactly ``length``."""
    text = str(value).strip()
    if len(text) != length:
        return False
    try:
        int(text, 16)
    except ValueError:
        return False
    return True


def _normalize_git_object_name(value: object) -> str:
    """Return a git object name (or digest) as lowercase, whitespace-stripped hex."""
    return str(value).strip().lower()


def _git_head_commit(root: Path) -> str:
    """Return the normalized 40-hex commit currently at ``HEAD``."""
    return _normalize_git_object_name(_git_text(root, "rev-parse", "HEAD"))


def _git_working_tree_is_clean(root: Path) -> bool:
    """Return True when the whole working tree reports no pending changes.

    Runs ``git status --porcelain=v1 --ignore-submodules=none`` with no path
    scoping. An initialized-but-modified submodule therefore counts as unclean,
    while an uninitialized submodule (which has no worktree content) does not
    appear in the output and does not trip the check.
    """
    status = _git_text(root, "status", "--porcelain=v1", "--ignore-submodules=none")
    return status == ""


def _git_ls_tree_gitlink(root: Path, path: str) -> str | None:
    """Return the normalized gitlink commit recorded at ``HEAD`` for ``path``.

    Runs ``git ls-tree HEAD -- <path>`` and returns the 40-hex commit from the
    ``160000 commit <sha>\\t<path>`` gitlink row whose entry path equals the
    requested path exactly, or None when no such row exists. The entry-path
    comparison matters because git resolves pathspec aliases (a leading
    ``./``, doubled slashes) to the canonical entry: without it, querying an
    alias would return another submodule's gitlink as if it were its own.
    """
    output = _git_stdout(root, "ls-tree", "HEAD", "--", path)
    for line in output.splitlines():
        if not line:
            continue
        metadata, tab, entry_path = line.partition("\t")
        if not tab:
            continue
        if entry_path != path:
            continue
        fields = metadata.split()
        if len(fields) != 3:
            continue
        mode, object_type, object_name = fields
        if mode != "160000" or object_type != "commit":
            continue
        return _normalize_git_object_name(object_name)
    return None


def _git_submodule_status_state(root: Path, path: str) -> str | None:
    """Return the leading state character of ``git submodule status -- <path>``.

    The leading character reports the submodule worktree state: ``" "`` means
    initialized at the pinned gitlink, ``"-"`` uninitialized, ``"+"`` checked
    out at a commit other than the gitlink, and ``"U"`` merge conflicts. Reading
    raw (unstripped) git output preserves the leading space. Returns None when
    the path produces no status line.
    """
    output = _git_stdout(root, "submodule", "status", "--", path)
    for line in output.splitlines():
        if not line:
            continue
        return line[0]
    return None


def _normalize_submodule_pin_map(
    submodule_pin_map: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    """Validate the pin-map shape and return normalized ``path/gitlink/kind`` rows.

    Enforces exactly :data:`_FROZEN_SUBMODULE_PIN_COUNT` entries whose path SET
    equals the keys of :data:`FROZEN_SUBMODULE_KIND_BY_PATH` exactly (canonical
    spelling, no aliases, no duplicates), 40-hex gitlinks, and per entry a kind
    equal to the canonical map's kind. The gate therefore never trusts the
    contract's own labels or spellings: a pin map that relabels a runtime
    submodule as scientific, or that pads the count with a git path alias of
    another submodule while omitting one (either of which would bypass the
    initialization requirement), is rejected outright.
    """
    pins = list(submodule_pin_map)
    if len(pins) != _FROZEN_SUBMODULE_PIN_COUNT:
        raise FrozenSourceCheckoutError(
            "Submodule pin map must have exactly "
            f"{_FROZEN_SUBMODULE_PIN_COUNT} entries; received {len(pins)}."
        )
    normalized: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    kind_counts = {SUBMODULE_KIND_CODE: 0, SUBMODULE_KIND_SCIENTIFIC: 0}
    for index, entry in enumerate(pins):
        if not isinstance(entry, Mapping):
            raise FrozenSourceCheckoutError(
                f"Submodule pin map entry {index} must be a mapping; received "
                f"{type(entry).__name__}."
            )
        missing_keys = {"path", "gitlink", "kind"} - set(entry)
        if missing_keys:
            raise FrozenSourceCheckoutError(
                f"Submodule pin map entry {index} is missing keys "
                f"{sorted(missing_keys)}."
            )
        path = entry["path"]
        kind = str(entry["kind"]).strip()
        gitlink = entry["gitlink"]
        if not isinstance(path, str) or path not in FROZEN_SUBMODULE_KIND_BY_PATH:
            # Exact canonical spelling only: no stripping, no alias
            # normalization. Git itself accepts path aliases (a leading "./",
            # doubled slashes, trailing slashes), so silently normalizing here
            # would let an alias entry impersonate another submodule and drop a
            # runtime submodule from the initialization check.
            raise FrozenSourceCheckoutError(
                f"Submodule pin map entry {index} path {path!r} is not a "
                "canonical frozen submodule path (exact spelling required); "
                f"expected one of {sorted(FROZEN_SUBMODULE_KIND_BY_PATH)}."
            )
        if path in seen_paths:
            raise FrozenSourceCheckoutError(
                f"Submodule pin map has a duplicate path: {path}."
            )
        if not _is_hex_string(gitlink, _GIT_OBJECT_NAME_HEX_LENGTH):
            raise FrozenSourceCheckoutError(
                f"Submodule pin map entry {path} has a non-40-hex gitlink: "
                f"{gitlink!r}."
            )
        if kind not in _FROZEN_SUBMODULE_KINDS:
            raise FrozenSourceCheckoutError(
                f"Submodule pin map entry {path} has unknown kind {kind!r}; "
                f"expected one of {sorted(_FROZEN_SUBMODULE_KINDS)}."
            )
        expected_kind = FROZEN_SUBMODULE_KIND_BY_PATH[path]
        if kind != expected_kind:
            raise FrozenSourceCheckoutError(
                f"Submodule pin map entry {path} declares kind {kind!r} but the "
                f"canonical path classification requires {expected_kind!r}; a "
                "frozen launch never trusts contract kind labels."
            )
        kind_counts[kind] += 1
        seen_paths.add(path)
        normalized.append(
            {
                "path": path,
                "gitlink": _normalize_git_object_name(gitlink),
                "kind": kind,
            }
        )
    missing_paths = set(FROZEN_SUBMODULE_KIND_BY_PATH) - seen_paths
    if missing_paths:
        raise FrozenSourceCheckoutError(
            "Submodule pin map path set must equal the canonical frozen "
            f"submodule paths exactly; missing {sorted(missing_paths)}."
        )
    if (
        kind_counts[SUBMODULE_KIND_CODE] != _FROZEN_CODE_SUBMODULE_PIN_COUNT
        or kind_counts[SUBMODULE_KIND_SCIENTIFIC]
        != _FROZEN_SCIENTIFIC_SUBMODULE_PIN_COUNT
    ):
        raise FrozenSourceCheckoutError(
            "Submodule pin map must split into exactly "
            f"{_FROZEN_CODE_SUBMODULE_PIN_COUNT} code and "
            f"{_FROZEN_SCIENTIFIC_SUBMODULE_PIN_COUNT} scientific entries; "
            f"received {kind_counts[SUBMODULE_KIND_CODE]} code and "
            f"{kind_counts[SUBMODULE_KIND_SCIENTIFIC]} scientific."
        )
    return normalized


def _require_freeze_manifest_digest(
    freeze_contract_path: Path | None,
    *,
    expected_manifest_digest: str,
) -> None:
    """Verify the on-disk freeze contract hashes to the externally signed digest."""
    if not _is_hex_string(expected_manifest_digest, _SHA256_HEX_LENGTH):
        raise FrozenSourceCheckoutError(
            "expected_manifest_digest must be a 64-hex SHA-256 string; received "
            f"{expected_manifest_digest!r}."
        )
    if freeze_contract_path is None:
        raise FrozenSourceCheckoutError(
            "expected_manifest_digest was provided without a freeze_contract_path "
            "to hash; cannot verify the freeze-manifest digest."
        )
    contract_path = Path(freeze_contract_path)
    if not contract_path.is_file():
        raise FrozenSourceCheckoutError(
            f"Freeze contract file is missing at {contract_path}; cannot verify "
            "the freeze-manifest digest."
        )
    actual_digest = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    expected_digest = _normalize_git_object_name(expected_manifest_digest)
    if actual_digest != expected_digest:
        raise FrozenSourceCheckoutError(
            "Freeze contract digest mismatch: on-disk contract hashes to "
            f"{actual_digest}, launch contract requires {expected_digest}."
        )


def require_frozen_source_checkout(
    *,
    root: Path | None = None,
    frozen_commit: str,
    submodule_pin_map: Sequence[Mapping[str, str]],
    expected_manifest_digest: str | None = None,
    freeze_contract_path: Path | None = None,
) -> None:
    """Verify the launch checkout matches the frozen experiment contract.

    A frozen launch runs from exactly one immutable state. Five invariants are
    enforced in order, and the first violated one is named in the raised
    :class:`FrozenSourceCheckoutError`:

    1. ``HEAD`` equals ``frozen_commit`` (full 40-hex, case-insensitive).
    2. The whole working tree is clean (empty ``git status --porcelain``).
    3. Every pinned submodule's ``HEAD`` gitlink equals its recorded ``gitlink``.
    4. Every ``kind == "code"`` submodule is initialized at its pinned commit.
    5. When ``expected_manifest_digest`` is given, the on-disk freeze contract
       bytes hash to it.

    The frozen commit and manifest digest come from the caller's external launch
    contract, never from a file inside the frozen commit, so the checkout cannot
    satisfy the gate by vouching for itself. Scientific submodules are gitlink-
    verified but not required to be initialized, so a compute node that omits
    them still passes.

    Args:
        root: Repository root to inspect. Defaults to this repository's root.
        frozen_commit: Full 40-hex commit the launch must run from.
        submodule_pin_map: The nine pinned submodules, each a mapping with keys
            ``path``, ``gitlink`` (40-hex), and ``kind`` (``"code"`` or
            ``"scientific"``).
        expected_manifest_digest: Optional 64-hex SHA-256 the on-disk freeze
            contract bytes must hash to. When given, ``freeze_contract_path`` is
            required.
        freeze_contract_path: Path to the on-disk freeze contract whose bytes
            back ``expected_manifest_digest``.

    Raises:
        FrozenSourceCheckoutError: If any frozen-checkout invariant is violated.
    """
    resolved_root = _resolve_source_tree_root(root)

    # Check 1: HEAD identity against the externally supplied frozen commit.
    if not _is_hex_string(frozen_commit, _GIT_OBJECT_NAME_HEX_LENGTH):
        raise FrozenSourceCheckoutError(
            "frozen_commit must be a full 40-hex commit SHA; received "
            f"{frozen_commit!r}."
        )
    expected_commit = _normalize_git_object_name(frozen_commit)
    head_commit = _git_head_commit(resolved_root)
    if head_commit != expected_commit:
        raise FrozenSourceCheckoutError(
            "Launch HEAD does not match the frozen commit: HEAD is "
            f"{head_commit}, frozen contract requires {expected_commit}."
        )

    # Check 2: whole-tree cleanliness.
    if not _git_working_tree_is_clean(resolved_root):
        raise FrozenSourceCheckoutError(
            "Launch working tree is not clean: a frozen launch requires an empty "
            "'git status --porcelain'. Commit, stash, or discard changes first."
        )

    # Check 3: submodule gitlink pins recorded at HEAD.
    pins = _normalize_submodule_pin_map(submodule_pin_map)
    for pin in pins:
        path = pin["path"]
        pinned_gitlink = pin["gitlink"]
        actual_gitlink = _git_ls_tree_gitlink(resolved_root, path)
        if actual_gitlink is None:
            raise FrozenSourceCheckoutError(
                f"Submodule gitlink missing at {path}: HEAD records no gitlink "
                f"there, frozen contract requires {pinned_gitlink}."
            )
        if actual_gitlink != pinned_gitlink:
            raise FrozenSourceCheckoutError(
                f"Submodule gitlink drift at {path}: HEAD pins {actual_gitlink}, "
                f"frozen contract requires {pinned_gitlink}."
            )

    # Check 4: code (runtime) submodules initialized at the pinned gitlink.
    for pin in pins:
        if pin["kind"] != SUBMODULE_KIND_CODE:
            continue
        path = pin["path"]
        state = _git_submodule_status_state(resolved_root, path)
        if state != _SUBMODULE_INITIALIZED_STATE:
            raise FrozenSourceCheckoutError(
                f"Code submodule {path} is not initialized at its pinned commit "
                f"(git submodule status state {state!r}); a frozen launch requires "
                "every runtime submodule provisioned. Run "
                "'git submodule update --init --recursive'."
            )

    # Check 5: freeze-manifest digest binding (external, non-circular).
    if expected_manifest_digest is not None:
        _require_freeze_manifest_digest(
            freeze_contract_path,
            expected_manifest_digest=expected_manifest_digest,
        )
