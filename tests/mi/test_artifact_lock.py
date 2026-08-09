from __future__ import annotations

import importlib
import json

import pytest

from mi.artifact_lock import (
    ARTIFACT_LOCK_SCHEMA_VERSION,
    ArtifactLock,
    artifact_lock_is_valid_or_absent,
    build_artifact_lock_payload,
    find_nearest_artifact_lock_path,
    infer_artifact_kind,
    load_artifact_lock,
    load_optional_artifact_lock,
    validate_artifact_lock_relative_path,
    verify_artifact_lock,
    write_artifact_lock,
)


def test_artifact_lock_not_exported_from_data_package():
    from mi import data

    assert not hasattr(data, "ARTIFACT_LOCK_SCHEMA_VERSION")
    assert not hasattr(data, "build_artifact_lock_payload")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("mi.data.artifact_lock")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("mi.data.file_io")


def test_build_artifact_lock_payload_records_relative_hashes(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")
    (root / "nested").mkdir()
    (root / "nested" / "line_graph_model.pt").write_bytes(b"checkpoint")

    payload = build_artifact_lock_payload(
        root,
        artifact_set="interpbench16-reproduction",
        root_name="meeting-results",
        metadata={"benchmark": "interpbench"},
    )

    assert payload["schema_version"] == ARTIFACT_LOCK_SCHEMA_VERSION
    assert payload["root_name"] == "meeting-results"
    assert payload["metadata"] == {"benchmark": "interpbench"}
    assert [entry["path"] for entry in payload["files"]] == [
        "nested/line_graph_model.pt",
        "summary.json",
    ]
    assert {entry["kind"] for entry in payload["files"]} == {"checkpoint", "summary"}
    assert str(root) not in json.dumps(payload)
    verify_artifact_lock(payload, root)


def test_build_artifact_lock_payload_defaults_dot_root_name(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(root)

    payload = build_artifact_lock_payload(
        ".",
        artifact_set="demo",
    )

    assert payload["root_name"] == "archive"


def test_build_artifact_lock_excludes_directory_trees(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    (root / "scratch").mkdir()
    (root / "scratch" / "debug.json").write_text("{}\n", encoding="utf-8")

    payload = build_artifact_lock_payload(
        root,
        artifact_set="demo",
        exclude_paths=(root / "scratch",),
    )

    assert [entry["path"] for entry in payload["files"]] == ["summary.json"]


def test_verify_artifact_lock_strict_ignores_directory_trees(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    payload = build_artifact_lock_payload(root, artifact_set="demo")
    (root / "scratch").mkdir()
    (root / "scratch" / "debug.json").write_text("{}\n", encoding="utf-8")

    verify_artifact_lock(
        payload,
        root,
        strict=True,
        ignore_paths=(root / "scratch",),
    )


def test_artifact_lock_roundtrip_and_strict_verification(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    lock_path = root / "artifact_lock.json"
    payload = build_artifact_lock_payload(
        root,
        artifact_set="demo",
        exclude_paths=(lock_path,),
    )

    write_artifact_lock(lock_path, payload)
    lock = load_artifact_lock(lock_path)

    assert isinstance(lock, ArtifactLock)
    verify_artifact_lock(lock, root, strict=True, ignore_paths=(lock_path,))


def test_optional_artifact_lock_verifies_nearest_ancestor_lock(tmp_path):
    root = tmp_path / "archive"
    nested = root / "compare" / "dagformer"
    nested.mkdir(parents=True)
    artifact = nested / "interpbench_eval.json"
    artifact.write_text("{}\n", encoding="utf-8")
    lock_path = root / "artifact_lock.json"
    payload = build_artifact_lock_payload(root, artifact_set="demo")
    write_artifact_lock(lock_path, payload)

    assert find_nearest_artifact_lock_path(artifact, stop_at=root) == lock_path
    assert load_optional_artifact_lock(root) is not None
    assert artifact_lock_is_valid_or_absent(artifact, stop_at=root)

    artifact.write_text('{"changed": true}\n', encoding="utf-8")

    assert not artifact_lock_is_valid_or_absent(artifact, stop_at=root)


def test_optional_artifact_lock_is_valid_when_absent(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    artifact = root / "summary.json"
    artifact.write_text("{}\n", encoding="utf-8")

    assert find_nearest_artifact_lock_path(artifact, stop_at=root) is None
    assert artifact_lock_is_valid_or_absent(artifact, stop_at=root)
    assert load_optional_artifact_lock(root) is None


def test_optional_artifact_lock_rejects_unlocked_artifact_under_locked_root(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    locked_artifact = root / "summary.json"
    locked_artifact.write_text("{}\n", encoding="utf-8")
    write_artifact_lock(
        root / "artifact_lock.json",
        build_artifact_lock_payload(root, artifact_set="demo"),
    )
    unlocked_artifact = root / "line_graph_dagformer.pt"
    unlocked_artifact.write_text("checkpoint\n", encoding="utf-8")

    assert artifact_lock_is_valid_or_absent(locked_artifact, stop_at=root)
    assert not artifact_lock_is_valid_or_absent(unlocked_artifact, stop_at=root)


def test_verify_artifact_lock_detects_missing_and_tampered_files(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    artifact = root / "summary.json"
    artifact.write_text("{}\n", encoding="utf-8")
    payload = build_artifact_lock_payload(root, artifact_set="demo")

    artifact.write_text('{"changed": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="size|sha256"):
        verify_artifact_lock(payload, root)

    artifact.unlink()
    with pytest.raises(FileNotFoundError, match="summary.json"):
        verify_artifact_lock(payload, root)


def test_verify_artifact_lock_strict_rejects_unlocked_files(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    payload = build_artifact_lock_payload(root, artifact_set="demo")
    (root / "extra.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unlocked files"):
        verify_artifact_lock(payload, root, strict=True)


def test_artifact_lock_rejects_unsafe_relative_paths():
    for path in (
        "",
        " graph.pt",
        "../graph.pt",
        "nested/../graph.pt",
        "C:/tmp/graph.pt",
        r"nested\graph.pt",
    ):
        with pytest.raises(ValueError, match="POSIX-relative"):
            validate_artifact_lock_relative_path(path)


def test_artifact_lock_rejects_local_path_metadata(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="metadata keys"):
        build_artifact_lock_payload(
            root,
            artifact_set="demo",
            metadata={"artifact_path": str(root)},
        )


def test_artifact_lock_rejects_path_like_metadata_keys_and_values(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="metadata keys"):
        build_artifact_lock_payload(
            root,
            artifact_set="demo",
            metadata={"data_root": "artifact-store"},
        )

    with pytest.raises(ValueError, match="local or secret-looking"):
        build_artifact_lock_payload(
            root,
            artifact_set="demo",
            metadata={"source": "/Users/example/archive"},
        )

    with pytest.raises(ValueError, match="metadata string values"):
        build_artifact_lock_payload(
            root,
            artifact_set="demo",
            metadata={"note": "line\nbreak"},
        )

    payload = build_artifact_lock_payload(
        root,
        artifact_set="demo",
        metadata={"note": "baseline (run 2)! #3"},
    )
    assert payload["metadata"]["note"] == "baseline (run 2)! #3"


def test_artifact_lock_allows_relative_paths_with_local_segment_names(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "logs").mkdir()
    (root / "logs" / "data").mkdir()
    (root / "logs" / "data" / "summary.json").write_text("{}\n", encoding="utf-8")

    payload = build_artifact_lock_payload(root, artifact_set="demo")

    assert [entry["path"] for entry in payload["files"]] == [
        "logs/data/summary.json"
    ]


def test_artifact_lock_from_dict_rejects_stale_content_digest(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    payload = build_artifact_lock_payload(root, artifact_set="demo")
    payload["files"][0]["size_bytes"] += 1

    with pytest.raises(ValueError, match="content_sha256"):
        ArtifactLock.from_dict(payload)


def test_artifact_lock_from_dict_rejects_schema_mismatch(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    payload = build_artifact_lock_payload(root, artifact_set="demo")
    payload["schema_version"] = ARTIFACT_LOCK_SCHEMA_VERSION + 1

    with pytest.raises(ValueError, match="schema_version"):
        ArtifactLock.from_dict(payload)


@pytest.mark.parametrize("bad_schema_version", [True, 1.0, "1"])
def test_artifact_lock_from_dict_rejects_non_integer_schema_version(
    tmp_path,
    bad_schema_version,
):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    payload = build_artifact_lock_payload(root, artifact_set="demo")
    payload["schema_version"] = bad_schema_version

    with pytest.raises(ValueError, match="schema_version"):
        ArtifactLock.from_dict(payload)


def test_artifact_lock_from_dict_rejects_missing_required_fields(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    payload = build_artifact_lock_payload(root, artifact_set="demo")
    missing_top_level = dict(payload)
    del missing_top_level["content_sha256"]

    with pytest.raises(ValueError, match="missing required field"):
        ArtifactLock.from_dict(missing_top_level)

    missing_file_field = dict(payload)
    missing_file_field["files"] = [dict(payload["files"][0])]
    del missing_file_field["files"][0]["size_bytes"]

    with pytest.raises(ValueError, match="missing required field"):
        ArtifactLock.from_dict(missing_file_field)


def test_artifact_lock_from_dict_rejects_unknown_fields_before_normalization(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "summary.json").write_text("{}\n", encoding="utf-8")
    payload = build_artifact_lock_payload(root, artifact_set="demo")
    unknown_top_level = dict(payload)
    unknown_top_level["checkout_path"] = "/home/example/repo"

    with pytest.raises(ValueError, match="local or secret-looking"):
        ArtifactLock.from_dict(unknown_top_level)

    unknown_file_field = dict(payload)
    unknown_file_field["files"] = [dict(payload["files"][0])]
    unknown_file_field["files"][0]["local_path"] = "/home/example/result.json"

    with pytest.raises(ValueError, match="local or secret-looking"):
        ArtifactLock.from_dict(unknown_file_field)

    unknown_non_path_field = dict(payload)
    unknown_non_path_field["extra"] = "value"

    with pytest.raises(ValueError, match="unknown fields"):
        ArtifactLock.from_dict(unknown_non_path_field)


def test_artifact_lock_from_dict_rejects_duplicate_and_unsorted_paths(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    (root / "a.json").write_text("{}\n", encoding="utf-8")
    (root / "b.json").write_text("{}\n", encoding="utf-8")
    payload = build_artifact_lock_payload(root, artifact_set="demo")
    duplicate = dict(payload)
    duplicate["files"] = [payload["files"][0], payload["files"][0]]

    with pytest.raises(ValueError, match="unique"):
        ArtifactLock.from_dict(duplicate)

    unsorted = dict(payload)
    unsorted["files"] = list(reversed(payload["files"]))

    with pytest.raises(ValueError, match="sorted"):
        ArtifactLock.from_dict(unsorted)


def test_build_artifact_lock_rejects_outside_root_includes(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="outside"):
        build_artifact_lock_payload(
            root,
            artifact_set="demo",
            include_paths=(outside,),
        )


@pytest.mark.parametrize(
    ("relative_path", "kind"),
    [
        ("line_graph_model.pt", "checkpoint"),
        ("line_graph_metrics.json", "metrics"),
        ("summary.json", "summary"),
        ("runtime_eval.json", "evaluation"),
        ("profile.jsonl", "profile"),
        ("slurm.out", "log"),
        ("manifest.json", "json"),
    ],
)
def test_infer_artifact_kind(relative_path, kind):
    assert infer_artifact_kind(relative_path) == kind
