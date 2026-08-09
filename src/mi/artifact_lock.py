"""Path-safe checksum locks for archived result artifacts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from mi.file_io import atomic_write_text, sha256_file


ARTIFACT_LOCK_SCHEMA_VERSION = 1
ARTIFACT_LOCK_FILENAME = "artifact_lock.json"

_HEX_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_SAFE_LABEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PATH_METADATA_KEY_PATTERN = re.compile(
    r"(^|_)(?:path|dir|root|home|checkout|token|secret)($|_)",
    re.IGNORECASE,
)
_LOCAL_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]"),
    re.compile(r"\\+"),
    re.compile(r"\\\\{2,}"),
    re.compile(
        r"(^|[\"'\s=])/"
        r"(?:Users|home|data|tmp|scratch|mnt|work|lustre|gpfs|nfs|private|var|Volumes)/"
    ),
    re.compile(r"file://", re.IGNORECASE),
    re.compile(r"olp_[A-Za-z0-9]+"),
    re.compile(r"(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\b(?:HF_TOKEN|GITHUB_TOKEN|OPENAI_API_KEY)\b"),
    re.compile(r'"artifact_path"\s*:'),
    re.compile(r'"checkout_path"\s*:'),
)


@dataclass(frozen=True)
class ArtifactLockFile:
    """One locked artifact file, addressed only by a POSIX-relative path."""

    path: str
    sha256: str
    size_bytes: int
    kind: str = "artifact"

    def __post_init__(self) -> None:
        validate_artifact_lock_relative_path(self.path)
        _validate_sha256(self.sha256, context=f"{self.path}.sha256")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"{self.path}.size_bytes must be an integer.")
        if self.size_bytes < 0:
            raise ValueError(f"{self.path}.size_bytes must be non-negative.")
        _validate_safe_label(self.kind, context=f"{self.path}.kind")

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": int(self.size_bytes),
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ArtifactLockFile":
        _reject_unknown_fields(
            payload,
            allowed_fields={"path", "sha256", "size_bytes", "kind"},
            context="artifact lock file",
        )
        return cls(
            path=_required_string_field(payload, "path", context="artifact lock file"),
            sha256=_required_string_field(
                payload, "sha256", context="artifact lock file"
            ),
            size_bytes=_required_int_field(
                payload, "size_bytes", context="artifact lock file"
            ),
            kind=_required_string_field(payload, "kind", context="artifact lock file"),
        )


@dataclass(frozen=True)
class ArtifactLock:
    """The recorded contents of one archived result directory."""

    artifact_set: str
    root_name: str
    files: tuple[ArtifactLockFile, ...]
    metadata: dict[str, object]
    content_sha256: str

    def __post_init__(self) -> None:
        _validate_safe_label(self.artifact_set, context="artifact_set")
        _validate_safe_label(self.root_name, context="root_name")
        _validate_metadata(self.metadata)
        if not self.files:
            raise ValueError("Artifact lock must contain at least one file.")
        paths = [entry.path for entry in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError("Artifact lock file paths must be unique.")
        if tuple(paths) != tuple(sorted(paths)):
            raise ValueError("Artifact lock files must be sorted by path.")
        _validate_sha256(self.content_sha256, context="content_sha256")
        expected = artifact_lock_content_sha256(self.files)
        if self.content_sha256 != expected:
            raise ValueError(
                "Artifact lock content_sha256 does not match the locked files."
            )
        validate_no_local_leaks_in_mapping(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": ARTIFACT_LOCK_SCHEMA_VERSION,
            "artifact_set": self.artifact_set,
            "root_name": self.root_name,
            "metadata": dict(self.metadata),
            "files": [entry.to_dict() for entry in self.files],
            "content_sha256": self.content_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ArtifactLock":
        validate_no_local_leaks_in_mapping(payload)
        _reject_unknown_fields(
            payload,
            allowed_fields={
                "schema_version",
                "artifact_set",
                "root_name",
                "metadata",
                "files",
                "content_sha256",
            },
            context="artifact lock",
        )
        _require_lock_schema(payload)
        raw_files = _required_field(payload, "files", context="artifact lock")
        if (
            isinstance(raw_files, (str, bytes))
            or not isinstance(raw_files, Sequence)
        ):
            raise ValueError("Artifact lock files must be an array.")
        metadata = _required_field(payload, "metadata", context="artifact lock")
        if not isinstance(metadata, Mapping):
            raise ValueError("Artifact lock metadata must be an object.")
        lock = cls(
            artifact_set=_required_string_field(
                payload, "artifact_set", context="artifact lock"
            ),
            root_name=_required_string_field(
                payload, "root_name", context="artifact lock"
            ),
            metadata=_validate_metadata(metadata),
            files=tuple(
                ArtifactLockFile.from_dict(_as_mapping(item, context="files[]"))
                for item in raw_files
            ),
            content_sha256=_required_string_field(
                payload, "content_sha256", context="artifact lock"
            ),
        )
        validate_no_local_leaks_in_artifact_lock(lock.to_dict())
        return lock


def build_artifact_lock_payload(
    root: Path | str,
    *,
    artifact_set: str,
    root_name: str | None = None,
    include_paths: Sequence[Path | str] | None = None,
    exclude_paths: Sequence[Path | str] = (),
    metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build a path-safe JSON lock payload for files under ``root``."""
    lock = build_artifact_lock(
        root,
        artifact_set=artifact_set,
        root_name=root_name,
        include_paths=include_paths,
        exclude_paths=exclude_paths,
        metadata=metadata,
    )
    return lock.to_dict()


def build_artifact_lock(
    root: Path | str,
    *,
    artifact_set: str,
    root_name: str | None = None,
    include_paths: Sequence[Path | str] | None = None,
    exclude_paths: Sequence[Path | str] = (),
    metadata: Mapping[str, object] | None = None,
) -> ArtifactLock:
    """Build an artifact lock from explicit files or directories under ``root``."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Artifact root does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Artifact root must be a directory: {root_path}")
    resolved_root = root_path.resolve()
    resolved_exclusions = _resolve_optional_exclude_paths(resolved_root, exclude_paths)
    entries: list[ArtifactLockFile] = []
    for file_path in _iter_lock_file_paths(
        resolved_root,
        include_paths=include_paths,
        exclude_paths=resolved_exclusions,
    ):
        relative_path = _relative_posix_path(resolved_root, file_path)
        entries.append(
            ArtifactLockFile(
                path=relative_path,
                sha256=sha256_file(file_path),
                size_bytes=int(file_path.stat().st_size),
                kind=infer_artifact_kind(relative_path),
            )
        )
    entries = sorted(entries, key=lambda entry: entry.path)
    lock = ArtifactLock(
        artifact_set=artifact_set,
        root_name=root_name or resolved_root.name,
        metadata={str(key): value for key, value in (metadata or {}).items()},
        files=tuple(entries),
        content_sha256=artifact_lock_content_sha256(entries),
    )
    validate_no_local_leaks_in_artifact_lock(lock.to_dict())
    return lock


def load_artifact_lock(path: Path | str) -> ArtifactLock:
    """Load and validate an artifact-lock JSON file."""
    lock_path = Path(path)
    payload_text = lock_path.read_text(encoding="utf-8")
    validate_no_local_leaks(payload_text)
    payload = json.loads(payload_text)
    return ArtifactLock.from_dict(_as_mapping(payload, context=str(lock_path)))


def write_artifact_lock(path: Path | str, payload: Mapping[str, object]) -> None:
    """Atomically write an artifact-lock payload with stable formatting."""
    lock = ArtifactLock.from_dict(payload)
    serialized = (
        json.dumps(lock.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    validate_no_local_leaks(serialized)
    atomic_write_text(Path(path), serialized)


def verify_artifact_lock(
    lock: ArtifactLock | Mapping[str, object],
    root: Path | str,
    *,
    strict: bool = False,
    ignore_paths: Sequence[Path | str] = (),
) -> None:
    """Verify locked file sizes and SHA256 digests under ``root``."""
    artifact_lock = (
        lock if isinstance(lock, ArtifactLock) else ArtifactLock.from_dict(lock)
    )
    root_path = Path(root)
    if not root_path.is_dir():
        raise NotADirectoryError(f"Artifact root must be a directory: {root_path}")
    resolved_root = root_path.resolve()
    expected_paths = {entry.path for entry in artifact_lock.files}
    for entry in artifact_lock.files:
        file_path = resolved_root / Path(PurePosixPath(entry.path))
        if not file_path.is_file():
            raise FileNotFoundError(f"Locked artifact is missing: {entry.path}")
        observed_size = int(file_path.stat().st_size)
        if observed_size != int(entry.size_bytes):
            raise ValueError(
                f"Locked artifact {entry.path!r} has size {observed_size}, "
                f"expected {int(entry.size_bytes)}."
            )
        observed_sha256 = sha256_file(file_path)
        if observed_sha256 != entry.sha256:
            raise ValueError(
                f"Locked artifact {entry.path!r} has sha256 {observed_sha256}, "
                f"expected {entry.sha256}."
            )
    if strict:
        ignored_paths = set(_resolve_ignore_paths(resolved_root, ignore_paths))
        observed_paths = {
            _relative_posix_path(resolved_root, path)
            for path in _iter_files(resolved_root)
            if not _is_excluded_path(path.resolve(), ignored_paths)
        }
        extra_paths = sorted(observed_paths - expected_paths)
        if extra_paths:
            raise ValueError(f"Artifact root contains unlocked files: {extra_paths}.")


def default_artifact_lock_path(root: Path | str) -> Path:
    """Return where a lock lives inside the directory it describes."""
    return Path(root) / ARTIFACT_LOCK_FILENAME


def load_optional_artifact_lock(
    root: Path | str,
    *,
    lock_path: Path | str | None = None,
    strict: bool = False,
) -> ArtifactLock | None:
    """Verify ``root`` against its lock if it has one.

    An absent lock returns ``None``, so a directory written before locks
    existed is still readable.
    A lock that is present but stale or malformed raises: it means the
    directory has changed since it was recorded.
    """
    resolved_root = Path(root)
    resolved_lock_path = (
        default_artifact_lock_path(resolved_root)
        if lock_path is None
        else Path(lock_path)
    )
    if not resolved_lock_path.exists():
        return None
    lock = load_artifact_lock(resolved_lock_path)
    ignore_paths = (
        (resolved_lock_path,)
        if _path_is_under_root(resolved_lock_path, resolved_root)
        else ()
    )
    verify_artifact_lock(
        lock,
        resolved_root,
        strict=strict,
        ignore_paths=ignore_paths,
    )
    return lock


def find_nearest_artifact_lock_path(
    path: Path | str,
    *,
    stop_at: Path | str | None = None,
) -> Path | None:
    """Search upward for the lock covering ``path``, or return ``None``."""
    raw_path = Path(path)
    current = raw_path if raw_path.is_dir() else raw_path.parent
    current = current.resolve(strict=False)
    stop = None if stop_at is None else Path(stop_at).resolve(strict=False)
    while True:
        lock_path = default_artifact_lock_path(current)
        if lock_path.exists():
            return lock_path
        if stop is not None and current == stop:
            return None
        parent = current.parent
        if parent == current:
            return None
        if stop is not None and not _path_is_under_root(parent, stop):
            return None
        current = parent


def artifact_lock_is_valid_or_absent(
    path: Path | str,
    *,
    stop_at: Path | str | None = None,
    strict: bool = False,
    verification_cache: MutableMapping[tuple[str, bool], bool] | None = None,
) -> bool:
    """Return whether the nearest artifact lock is absent or verifies cleanly."""
    lock_path = find_nearest_artifact_lock_path(path, stop_at=stop_at)
    if lock_path is None:
        return True
    cache_key = (str(lock_path.resolve(strict=False)), bool(strict))
    if verification_cache is not None and cache_key in verification_cache:
        if not verification_cache[cache_key]:
            return False
        try:
            lock = load_artifact_lock(lock_path)
        except (OSError, ValueError, json.JSONDecodeError):
            verification_cache[cache_key] = False
            return False
    else:
        try:
            loaded_lock = load_optional_artifact_lock(
                lock_path.parent,
                lock_path=lock_path,
                strict=strict,
            )
        except (OSError, ValueError, json.JSONDecodeError):
            if verification_cache is not None:
                verification_cache[cache_key] = False
            return False
        if loaded_lock is None:
            return True
        lock = loaded_lock
        if verification_cache is not None:
            verification_cache[cache_key] = True
    return _artifact_lock_contains_path(lock, root=lock_path.parent, path=Path(path))


def artifact_lock_content_sha256(files: Iterable[ArtifactLockFile]) -> str:
    """Return a stable digest over locked paths, sizes, kinds, and file hashes."""
    digest = hashlib.sha256()
    for entry in sorted(files, key=lambda item: item.path):
        digest.update(entry.path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(entry.sha256.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(int(entry.size_bytes)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(entry.kind.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def validate_artifact_lock_relative_path(path: str) -> str:
    """Return ``path`` unchanged, or raise ``ValueError``.

    Rejects absolute paths, backslashes, drive letters, surrounding
    whitespace, empty segments, and any ``..``, so a lock cannot name a file
    outside the directory it describes or fail to round-trip across platforms.
    """
    raw_path = str(path)
    stripped = raw_path.strip()
    posix_path = PurePosixPath(stripped)
    invalid_parts = {"", ".", ".."}
    if (
        not stripped
        or stripped != raw_path
        or "\\" in stripped
        or ":" in stripped
        or posix_path.is_absolute()
        or any(part in invalid_parts for part in posix_path.parts)
    ):
        raise ValueError(
            "Artifact-lock paths must be non-empty POSIX-relative paths "
            f"without parent traversal, got {path!r}."
        )
    return stripped


def validate_no_local_leaks_in_artifact_lock(payload: Mapping[str, object]) -> None:
    """Reject local paths, known token shapes, and path-bearing metadata keys."""
    validate_no_local_leaks_in_mapping(payload)


def validate_no_local_leaks_in_mapping(payload: Mapping[str, object]) -> None:
    """Reject local paths and tokens in a JSON-compatible mapping."""
    validate_no_local_leaks(json.dumps(payload, sort_keys=True, allow_nan=False))


def validate_no_local_leaks(payload_text: str) -> None:
    """Reject machine-local paths, checkout paths, artifact paths, and tokens."""
    for pattern in _LOCAL_LEAK_PATTERNS:
        match = pattern.search(payload_text)
        if match is not None:
            raise ValueError(
                "Artifact lock contains local or secret-looking text matching "
                f"{pattern.pattern!r}: {match.group(0)!r}."
            )


def infer_artifact_kind(relative_path: str) -> str:
    """Infer a stable coarse artifact kind from a relative path."""
    name = PurePosixPath(relative_path).name.lower()
    suffix = PurePosixPath(relative_path).suffix.lower()
    if suffix in {".pt", ".pth", ".ckpt"}:
        return "checkpoint"
    if name.endswith("_metrics.json"):
        return "metrics"
    if name == "summary.json" or name.endswith(".summary.json"):
        return "summary"
    if "eval" in name and suffix == ".json":
        return "evaluation"
    if "profile" in name and suffix in {".json", ".jsonl"}:
        return "profile"
    if suffix in {".out", ".log"}:
        return "log"
    if suffix == ".json":
        return "json"
    return "artifact"


def _artifact_lock_contains_path(
    lock: ArtifactLock,
    *,
    root: Path,
    path: Path,
) -> bool:
    try:
        relative_path = validate_artifact_lock_relative_path(
            _path_to_posix(
                path.resolve(strict=False).relative_to(root.resolve(strict=False))
            )
        )
    except (OSError, ValueError):
        return False
    return relative_path in {entry.path for entry in lock.files}


def _iter_lock_file_paths(
    root: Path,
    *,
    include_paths: Sequence[Path | str] | None,
    exclude_paths: set[Path],
) -> list[Path]:
    raw_includes = include_paths if include_paths is not None else ("",)
    files: dict[str, Path] = {}
    for raw_include in raw_includes:
        include_path, _ = _resolve_under_root(root, raw_include)
        for file_path in _iter_files(include_path):
            resolved_file = file_path.resolve()
            if _is_excluded_path(resolved_file, exclude_paths):
                continue
            files[_relative_posix_path(root, resolved_file)] = resolved_file
    if not files:
        raise ValueError("Artifact lock must include at least one file.")
    return [files[key] for key in sorted(files)]


def _iter_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
    raise FileNotFoundError(f"Artifact lock path does not exist: {path}")


def _resolve_under_root(root: Path, path: Path | str) -> tuple[Path, str]:
    raw_path = Path(path)
    candidate = raw_path if raw_path.is_absolute() else root / raw_path
    resolved = candidate.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Artifact path is outside the artifact root: {path}") from exc
    relative_path = _path_to_posix(relative)
    if relative_path:
        validate_artifact_lock_relative_path(relative_path)
    return resolved, relative_path


def _resolve_ignore_paths(root: Path, paths: Sequence[Path | str]) -> list[Path]:
    return [_resolve_under_root(root, path)[0] for path in paths]


def _resolve_optional_exclude_paths(root: Path, paths: Sequence[Path | str]) -> set[Path]:
    resolved_paths: set[Path] = set()
    for path in paths:
        try:
            resolved, _relative = _resolve_under_root(root, path)
        except ValueError:
            continue
        resolved_paths.add(resolved)
    return resolved_paths


def _is_excluded_path(path: Path, excluded_paths: set[Path]) -> bool:
    for excluded_path in excluded_paths:
        if path == excluded_path or path.is_relative_to(excluded_path):
            return True
    return False


def _path_is_under_root(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
    except ValueError:
        return False
    return True


def _relative_posix_path(root: Path, path: Path) -> str:
    return validate_artifact_lock_relative_path(
        _path_to_posix(path.resolve().relative_to(root))
    )


def _path_to_posix(path: Path) -> str:
    if str(path) in {"", "."}:
        return ""
    return PurePosixPath(*path.parts).as_posix()


def _require_lock_schema(payload: Mapping[str, object]) -> None:
    observed = payload.get("schema_version")
    if (
        isinstance(observed, bool)
        or not isinstance(observed, int)
        or observed != ARTIFACT_LOCK_SCHEMA_VERSION
    ):
        raise ValueError(
            "Expected artifact lock schema_version "
            f"{ARTIFACT_LOCK_SCHEMA_VERSION}, got {observed!r}."
        )


def _reject_unknown_fields(
    payload: Mapping[str, object],
    *,
    allowed_fields: set[str],
    context: str,
) -> None:
    unknown_fields = sorted(str(key) for key in payload if str(key) not in allowed_fields)
    if unknown_fields:
        raise ValueError(f"{context} has unknown fields: {unknown_fields}.")


def _required_field(
    payload: Mapping[str, object], key: str, *, context: str
) -> object:
    if key not in payload:
        raise ValueError(f"{context} is missing required field {key!r}.")
    return payload[key]


def _required_string_field(
    payload: Mapping[str, object], key: str, *, context: str
) -> str:
    value = _required_field(payload, key, context=context)
    if not isinstance(value, str):
        raise ValueError(f"{context} field {key!r} must be a string.")
    return value


def _required_int_field(
    payload: Mapping[str, object], key: str, *, context: str
) -> int:
    value = _required_field(payload, key, context=context)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} field {key!r} must be an integer.")
    return value


def _validate_metadata(metadata: Mapping[object, object]) -> dict[str, object]:
    normalized: dict[str, object] = {}
    for key, value in metadata.items():
        if not isinstance(key, str):
            raise ValueError("Artifact lock metadata keys must be strings.")
        _validate_safe_label(key, context="metadata key")
        if _PATH_METADATA_KEY_PATTERN.search(key):
            raise ValueError(
                "Artifact lock metadata keys must not describe local paths, "
                f"directories, roots, tokens, or secrets: {key!r}."
            )
        if not _is_json_scalar(value):
            raise ValueError(
                "Artifact lock metadata values must be simple JSON scalars."
            )
        if isinstance(value, str) and not _is_plain_metadata_string(value):
            raise ValueError(
                "Artifact lock metadata string values must be plain printable "
                "ASCII without escapes or backslashes."
            )
        normalized[key] = value
    return normalized


def _is_json_scalar(value: object) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _is_plain_metadata_string(value: str) -> bool:
    return "\\" not in value and all(
        0x20 <= ord(character) <= 0x7E for character in value
    )


def _as_mapping(value: object, *, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be an object.")
    return value


def _validate_sha256(value: str, *, context: str) -> None:
    if _HEX_SHA256_PATTERN.fullmatch(str(value)) is None:
        raise ValueError(f"{context} must be a lowercase hex SHA256 digest.")


def _validate_safe_label(value: str, *, context: str) -> None:
    if _SAFE_LABEL_PATTERN.fullmatch(str(value)) is None:
        raise ValueError(
            f"{context} must be a non-empty label containing only letters, "
            "digits, dot, underscore, or hyphen."
        )


__all__ = [
    "ARTIFACT_LOCK_SCHEMA_VERSION",
    "ARTIFACT_LOCK_FILENAME",
    "ArtifactLock",
    "ArtifactLockFile",
    "artifact_lock_is_valid_or_absent",
    "artifact_lock_content_sha256",
    "build_artifact_lock",
    "build_artifact_lock_payload",
    "default_artifact_lock_path",
    "find_nearest_artifact_lock_path",
    "infer_artifact_kind",
    "load_artifact_lock",
    "load_optional_artifact_lock",
    "validate_artifact_lock_relative_path",
    "validate_no_local_leaks",
    "validate_no_local_leaks_in_artifact_lock",
    "verify_artifact_lock",
    "write_artifact_lock",
]
