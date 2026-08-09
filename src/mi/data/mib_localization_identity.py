"""Recording exactly which data a MIB feature bank was built from.

A bank fixes a prefix of the filtered public-test split, and that prefix
depends on the source commit, the target model, and the filter itself.
Binding all three into the bank's manifest is what lets a later evaluation
check it is scoring the split it thinks it is, rather than one that shifted
underneath it.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from mi.data.mib_protocol import (
    MIB_LOCALIZATION_CONTEXT_BUDGET,
    MIB_LOCALIZATION_SPLIT,
)
from mi.evaluation.official_mib_api import official_mib_source_identity


MIB_LOCALIZATION_IDENTITY_SCHEMA_VERSION = 1
MIB_LOCALIZATION_IDENTITY_METADATA_FIELD = "mib_localization_identity"
MIB_LOCALIZATION_PUBLIC_TEST_ORDER = "official_filtered_public_test_order"
MIB_LOCALIZATION_PREFIX_RULE = "first_min_100_filtered_public_test_examples"
MIB_SUBMODULE_PATH = "submodules/mib-circuit-track"
_GIT_OBJECT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def _require_text(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"MIB localization identity field {field_name!r} must be a "
            "non-empty string."
        )
    return value.strip()


def _require_git_object(value: object, *, field_name: str) -> str:
    resolved = _require_text(value, field_name=field_name).lower()
    if _GIT_OBJECT_PATTERN.fullmatch(resolved) is None:
        raise ValueError(
            f"MIB localization identity field {field_name!r} must be a "
            f"40-character Git object ID, got {value!r}."
        )
    return resolved


def _require_positive_int(value: object, *, field_name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(
            f"MIB localization identity field {field_name!r} must be a "
            "positive integer."
        )
    return value


def _require_exact_keys(
    value: object,
    expected_keys: set[str],
    *,
    field_name: str,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(
            f"MIB localization identity field {field_name!r} must be a mapping."
        )
    observed_keys = {str(key) for key in value}
    if observed_keys != expected_keys:
        raise ValueError(
            f"MIB localization identity field {field_name!r} has keys "
            f"{sorted(observed_keys)}, expected {sorted(expected_keys)}."
        )
    return value


def _normalized_string_mapping(
    value: Mapping[object, object],
    *,
    field_name: str,
) -> tuple[tuple[str, str], ...]:
    normalized: dict[str, str] = {}
    for raw_key, raw_value in value.items():
        key = _require_text(raw_key, field_name=f"{field_name}.<key>")
        if key in normalized:
            raise ValueError(
                f"MIB localization identity field {field_name!r} contains "
                f"duplicate key {key!r}."
            )
        normalized[key] = _require_text(
            raw_value,
            field_name=f"{field_name}.{key}",
        )
    if not normalized:
        raise ValueError(
            f"MIB localization identity field {field_name!r} must not be empty."
        )
    return tuple(sorted(normalized.items()))


@dataclass(frozen=True)
class MIBLocalizationIdentity:
    """One exact source, target, and filtered public-test identity."""

    task_id: str
    source_commit: str
    source_tree: str
    mib_gitlink: str
    model_id: str
    model_revision: str
    tokenizer_id: str
    tokenizer_revision: str
    evaluator_identity: tuple[tuple[str, str], ...]
    public_test_fingerprint: str
    public_test_total_count: int
    public_test_order: str
    prefix_rule: str
    realized_count: int

    def __post_init__(self) -> None:
        text_fields = (
            "task_id",
            "model_id",
            "tokenizer_id",
            "public_test_fingerprint",
        )
        for field_name in text_fields:
            object.__setattr__(
                self,
                field_name,
                _require_text(getattr(self, field_name), field_name=field_name),
            )
        git_fields = (
            "source_commit",
            "source_tree",
            "mib_gitlink",
            "model_revision",
            "tokenizer_revision",
        )
        for field_name in git_fields:
            object.__setattr__(
                self,
                field_name,
                _require_git_object(
                    getattr(self, field_name),
                    field_name=field_name,
                ),
            )
        evaluator_identity = _normalized_string_mapping(
            dict(self.evaluator_identity),
            field_name="evaluator",
        )
        object.__setattr__(self, "evaluator_identity", evaluator_identity)
        evaluator = dict(evaluator_identity)
        expected_evaluator = official_mib_source_identity()
        if evaluator != expected_evaluator:
            raise ValueError(
                "MIB localization identity evaluator does not match the "
                "authenticated official MIB source identity."
            )
        if expected_evaluator["mib_fork_commit"] != self.mib_gitlink:
            raise ValueError(
                "MIB localization identity evaluator commit does not match "
                "the repository MIB gitlink."
            )
        object.__setattr__(
            self,
            "public_test_total_count",
            _require_positive_int(
                self.public_test_total_count,
                field_name="public_test.total_count",
            ),
        )
        object.__setattr__(
            self,
            "realized_count",
            _require_positive_int(
                self.realized_count,
                field_name="public_test.realized_count",
            ),
        )
        if self.public_test_order != MIB_LOCALIZATION_PUBLIC_TEST_ORDER:
            raise ValueError(
                "MIB localization identity must use the official filtered "
                "public-test order."
            )
        if self.prefix_rule != MIB_LOCALIZATION_PREFIX_RULE:
            raise ValueError(
                "MIB localization identity must use the canonical first-min-100 "
                "public-test prefix."
            )
        expected_count = min(
            MIB_LOCALIZATION_CONTEXT_BUDGET,
            self.public_test_total_count,
        )
        if self.realized_count != expected_count:
            raise ValueError(
                "MIB localization identity realized_count does not equal "
                "min(100, public_test_total_count): "
                f"observed={self.realized_count} expected={expected_count}."
            )

    def to_metadata(self) -> dict[str, object]:
        """Return the compact JSON-compatible manifest block."""
        return {
            "schema_version": MIB_LOCALIZATION_IDENTITY_SCHEMA_VERSION,
            "task_id": self.task_id,
            "source": {
                "commit": self.source_commit,
                "tree": self.source_tree,
                "mib_gitlink": self.mib_gitlink,
            },
            "model": {
                "id": self.model_id,
                "revision": self.model_revision,
            },
            "tokenizer": {
                "id": self.tokenizer_id,
                "revision": self.tokenizer_revision,
            },
            "evaluator": dict(self.evaluator_identity),
            "public_test": {
                "fingerprint": self.public_test_fingerprint,
                "order": self.public_test_order,
                "total_count": self.public_test_total_count,
                "prefix_rule": self.prefix_rule,
                "realized_count": self.realized_count,
            },
        }

    @classmethod
    def from_metadata(
        cls,
        value: Mapping[str, object],
    ) -> "MIBLocalizationIdentity":
        """Parse one exact localization identity block."""
        payload = _require_exact_keys(
            value,
            {
                "schema_version",
                "task_id",
                "source",
                "model",
                "tokenizer",
                "evaluator",
                "public_test",
            },
            field_name=MIB_LOCALIZATION_IDENTITY_METADATA_FIELD,
        )
        schema_version = payload["schema_version"]
        if (
            type(schema_version) is not int
            or schema_version != MIB_LOCALIZATION_IDENTITY_SCHEMA_VERSION
        ):
            raise ValueError(
                "MIB localization identity requires schema version "
                f"{MIB_LOCALIZATION_IDENTITY_SCHEMA_VERSION}, got "
                f"{schema_version!r}."
            )
        source = _require_exact_keys(
            payload["source"],
            {"commit", "tree", "mib_gitlink"},
            field_name="source",
        )
        model = _require_exact_keys(
            payload["model"],
            {"id", "revision"},
            field_name="model",
        )
        tokenizer = _require_exact_keys(
            payload["tokenizer"],
            {"id", "revision"},
            field_name="tokenizer",
        )
        evaluator = payload["evaluator"]
        if not isinstance(evaluator, Mapping):
            raise ValueError(
                "MIB localization identity field 'evaluator' must be a mapping."
            )
        public_test = _require_exact_keys(
            payload["public_test"],
            {
                "fingerprint",
                "order",
                "total_count",
                "prefix_rule",
                "realized_count",
            },
            field_name="public_test",
        )
        return cls(
            task_id=payload["task_id"],
            source_commit=source["commit"],
            source_tree=source["tree"],
            mib_gitlink=source["mib_gitlink"],
            model_id=model["id"],
            model_revision=model["revision"],
            tokenizer_id=tokenizer["id"],
            tokenizer_revision=tokenizer["revision"],
            evaluator_identity=_normalized_string_mapping(
                evaluator,
                field_name="evaluator",
            ),
            public_test_fingerprint=public_test["fingerprint"],
            public_test_total_count=public_test["total_count"],
            public_test_order=public_test["order"],
            prefix_rule=public_test["prefix_rule"],
            realized_count=public_test["realized_count"],
        )


def _git_stdout(repository_root: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repository_root), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Could not resolve MIB localization source identity with "
            f"git {' '.join(args)!r}."
        ) from exc
    output = completed.stdout.strip()
    if not output:
        raise RuntimeError(
            f"Git {' '.join(args)!r} returned no MIB localization identity."
        )
    return output


def _git_status(repository_root: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repository_root), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Could not validate MIB localization source checkout with "
            f"git {' '.join(args)!r}."
        ) from exc
    return completed.stdout.strip()


def repository_localization_source_identity(
    repository_root: Path | str | None = None,
) -> tuple[str, str, str]:
    """Return the exact clean commit, tree, and initialized MIB gitlink."""
    root = (
        Path(repository_root).resolve()
        if repository_root is not None
        else Path(__file__).resolve().parents[3]
    )
    status = _git_status(
        root,
        "status",
        "--porcelain=v1",
        "--untracked-files=no",
        "--ignore-submodules=all",
    )
    if status:
        raise RuntimeError(
            "MIB localization identity requires a clean tracked source tree; "
            f"git status reported {status!r}."
        )
    source_commit = _require_git_object(
        _git_stdout(root, "rev-parse", "HEAD"),
        field_name="source_commit",
    )
    source_tree = _require_git_object(
        _git_stdout(root, "rev-parse", "HEAD^{tree}"),
        field_name="source_tree",
    )
    record = _git_stdout(root, "ls-tree", "HEAD", "--", MIB_SUBMODULE_PATH)
    fields = record.split(None, 3)
    if (
        len(fields) != 4
        or fields[0] != "160000"
        or fields[1] != "commit"
        or fields[3] != MIB_SUBMODULE_PATH
    ):
        raise RuntimeError(
            "Repository tree does not contain the expected MIB gitlink at "
            f"{MIB_SUBMODULE_PATH!r}: {record!r}."
        )
    mib_gitlink = _require_git_object(fields[2], field_name="mib_gitlink")
    submodule_root = root / MIB_SUBMODULE_PATH
    if not (submodule_root / ".git").exists():
        raise RuntimeError(
            "MIB localization identity requires the initialized dependency at "
            f"{MIB_SUBMODULE_PATH!r}."
        )
    submodule_head = _require_git_object(
        _git_stdout(submodule_root, "rev-parse", "HEAD"),
        field_name="mib_gitlink",
    )
    if submodule_head != mib_gitlink:
        raise RuntimeError(
            "Initialized MIB dependency HEAD does not match the repository "
            f"gitlink: checked_out={submodule_head} pinned={mib_gitlink}."
        )
    submodule_status = _git_status(
        submodule_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=no",
    )
    if submodule_status:
        raise RuntimeError(
            "MIB localization identity requires a clean tracked MIB dependency; "
            f"git status reported {submodule_status!r}."
        )
    return source_commit, source_tree, mib_gitlink


def _snapshot_revision_from_path(path: object) -> str | None:
    if not isinstance(path, (str, Path)):
        return None
    parts = Path(path).parts
    for index, part in enumerate(parts[:-1]):
        if part.lower() == "snapshots" and index + 1 < len(parts):
            candidate = parts[index + 1].lower()
            if _GIT_OBJECT_PATTERN.fullmatch(candidate) is not None:
                return candidate
    return None


def _object_revision(value: object) -> str | None:
    if value is None:
        return None
    for field_name in (
        "_commit_hash",
        "commit_hash",
        "model_revision",
        "revision",
    ):
        candidate = getattr(value, field_name, None)
        if (
            isinstance(candidate, str)
            and _GIT_OBJECT_PATTERN.fullmatch(candidate.lower()) is not None
        ):
            return candidate.lower()
    init_kwargs = getattr(value, "init_kwargs", None)
    if isinstance(init_kwargs, Mapping):
        candidate = init_kwargs.get("_commit_hash")
        if (
            isinstance(candidate, str)
            and _GIT_OBJECT_PATTERN.fullmatch(candidate.lower()) is not None
        ):
            return candidate.lower()
    return None


def _candidate_repo_ids(values: Sequence[object]) -> tuple[str, ...]:
    candidates: list[str] = []
    for value in values:
        if not isinstance(value, str):
            continue
        candidate = value.strip()
        if not candidate or Path(candidate).is_absolute() or candidate in candidates:
            continue
        candidates.append(candidate)
    return tuple(candidates)


def _cached_huggingface_revision(
    repo_ids: Sequence[str],
    filenames: Sequence[str],
) -> tuple[str, str] | None:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    for repo_id in repo_ids:
        revisions: set[str] = set()
        for filename in filenames:
            try:
                cached_path = try_to_load_from_cache(
                    repo_id,
                    filename,
                    revision="main",
                )
            except Exception:
                continue
            revision = _snapshot_revision_from_path(cached_path)
            if revision is not None:
                revisions.add(revision)
        if len(revisions) > 1:
            raise RuntimeError(
                f"Cached files for Hugging Face repository {repo_id!r} resolve "
                f"to multiple revisions: {sorted(revisions)}."
            )
        if revisions:
            return repo_id, next(iter(revisions))
    return None


def _model_identity(task: Any) -> tuple[str, str]:
    declared_model_id = _require_text(
        getattr(task, "model_id", None) or getattr(task, "hf_model_name", None),
        field_name="model_id",
    )
    explicit = getattr(task, "model_revision", None)
    if explicit is not None:
        return declared_model_id, _require_git_object(
            explicit,
            field_name="model_revision",
        )
    model = getattr(task, "model", None)
    config = getattr(model, "cfg", None)
    direct = _object_revision(model) or _object_revision(config)
    if direct is not None:
        repo_ids = _candidate_repo_ids(
            (
                getattr(model, "name_or_path", None),
                getattr(config, "_name_or_path", None),
                declared_model_id,
            )
        )
        if not repo_ids:
            raise RuntimeError(
                "Could not pair the immutable model revision with a model "
                f"repository for MIB task {getattr(task, 'task_id', '<unknown>')!r}."
            )
        return repo_ids[0], direct
    tokenizer = getattr(task, "tokenizer", None)
    repo_ids = _candidate_repo_ids(
        (
            declared_model_id,
            getattr(config, "model_name", None),
            getattr(config, "tokenizer_name", None),
            getattr(tokenizer, "name_or_path", None),
        )
    )
    cached = _cached_huggingface_revision(
        repo_ids,
        (
            "config.json",
            "model.safetensors.index.json",
            "model.safetensors",
            "pytorch_model.bin.index.json",
            "pytorch_model.bin",
            "ll_model_cfg.pkl",
            "ioi_all_splits/ll_model_100_100_80.pth",
        ),
    )
    if cached is None:
        raise RuntimeError(
            "Could not resolve the immutable model revision for MIB task "
            f"{getattr(task, 'task_id', '<unknown>')!r}."
        )
    return cached


def _tokenizer_identity(task: Any) -> tuple[str, str]:
    tokenizer = getattr(task, "tokenizer", None)
    repo_ids = _candidate_repo_ids(
        (
            getattr(task, "tokenizer_id", None),
            getattr(tokenizer, "name_or_path", None),
            getattr(task, "hf_model_name", None),
        )
    )
    if not repo_ids:
        raise RuntimeError(
            "Could not resolve the tokenizer identifier for MIB task "
            f"{getattr(task, 'task_id', '<unknown>')!r}."
        )
    explicit = getattr(task, "tokenizer_revision", None)
    if explicit is not None:
        return repo_ids[0], _require_git_object(
            explicit,
            field_name="tokenizer_revision",
        )
    direct = _object_revision(tokenizer)
    if direct is not None:
        return repo_ids[0], direct
    cached = _cached_huggingface_revision(
        repo_ids,
        (
            "tokenizer_config.json",
            "tokenizer.json",
            "vocab.json",
            "tokenizer.model",
        ),
    )
    if cached is None:
        raise RuntimeError(
            "Could not resolve the immutable tokenizer revision for MIB task "
            f"{getattr(task, 'task_id', '<unknown>')!r}."
        )
    return cached


def _public_test_identity(task: Any) -> tuple[str, int]:
    getter = getattr(task, "get_filtered_dataset_identity", None)
    if not callable(getter):
        raise RuntimeError(
            f"MIB task {getattr(task, 'task_id', '<unknown>')!r} cannot expose "
            "its filtered public-test identity."
        )
    fingerprint, count = getter(MIB_LOCALIZATION_SPLIT)
    return (
        _require_text(
            fingerprint,
            field_name="public_test.fingerprint",
        ),
        _require_positive_int(
            count,
            field_name="public_test.total_count",
        ),
    )


def build_mib_localization_identity(
    task: Any,
    *,
    realized_count: int,
    repository_root: Path | str | None = None,
) -> MIBLocalizationIdentity:
    """Build the compact identity for one materialized public-test prefix."""
    source_commit, source_tree, mib_gitlink = (
        repository_localization_source_identity(repository_root)
    )
    model_id, model_revision = _model_identity(task)
    tokenizer_id, tokenizer_revision = _tokenizer_identity(task)
    fingerprint, total_count = _public_test_identity(task)
    return MIBLocalizationIdentity(
        task_id=getattr(task, "task_id", None),
        source_commit=source_commit,
        source_tree=source_tree,
        mib_gitlink=mib_gitlink,
        model_id=model_id,
        model_revision=model_revision,
        tokenizer_id=tokenizer_id,
        tokenizer_revision=tokenizer_revision,
        evaluator_identity=tuple(sorted(official_mib_source_identity().items())),
        public_test_fingerprint=fingerprint,
        public_test_total_count=total_count,
        public_test_order=MIB_LOCALIZATION_PUBLIC_TEST_ORDER,
        prefix_rule=MIB_LOCALIZATION_PREFIX_RULE,
        realized_count=realized_count,
    )


def require_mib_localization_identity(
    metadata: Mapping[str, object],
) -> MIBLocalizationIdentity:
    """Parse the required compact identity block from manifest metadata."""
    value = metadata.get(MIB_LOCALIZATION_IDENTITY_METADATA_FIELD)
    if not isinstance(value, Mapping):
        raise ValueError(
            "MIB feature-bank manifest is missing the compact localization "
            "identity block."
        )
    return MIBLocalizationIdentity.from_metadata(value)


def validate_mib_runtime_localization_identity(
    task: Any,
    expected: MIBLocalizationIdentity,
) -> None:
    """Compare bank semantics to the live target before official evaluation."""
    if not isinstance(expected, MIBLocalizationIdentity):
        raise TypeError(
            "MIB runtime localization validation requires a parsed identity."
        )
    observed = build_mib_localization_identity(
        task,
        realized_count=expected.realized_count,
    )
    # Commit and tree identify the immutable bank producer. The clean evaluator
    # consumer source is authenticated separately in its evaluation artifact.
    observed_bank_semantics = replace(
        observed,
        source_commit=expected.source_commit,
        source_tree=expected.source_tree,
    )
    if observed_bank_semantics != expected:
        raise ValueError(
            "Live MIB target, dependency, evaluator, or filtered public-test "
            "identity does not match the localization feature bank. The bank "
            "producer source remains authenticated by the bank content identity "
            "and is intentionally independent from the evaluator consumer source: "
            f"observed={observed.to_metadata()!r} "
            f"expected={expected.to_metadata()!r}."
        )


__all__ = [
    "MIB_LOCALIZATION_IDENTITY_METADATA_FIELD",
    "MIB_LOCALIZATION_IDENTITY_SCHEMA_VERSION",
    "MIB_LOCALIZATION_PREFIX_RULE",
    "MIB_LOCALIZATION_PUBLIC_TEST_ORDER",
    "MIBLocalizationIdentity",
    "build_mib_localization_identity",
    "repository_localization_source_identity",
    "require_mib_localization_identity",
    "validate_mib_runtime_localization_identity",
]
