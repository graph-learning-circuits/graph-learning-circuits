"""Tests for the paths, SHA-256 identifier, and result names of the evaluation split."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import mi.utils.structural_splits as splits


def _repo_with_split(tmp_path: Path, monkeypatch) -> Path:
    directory = tmp_path / "config" / "splits" / "split_b"
    directory.mkdir(parents=True)
    (directory / "spec.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(splits, "get_repo_root", lambda: tmp_path)
    return directory


def test_default_and_explicit_split_use_the_submitted_paths(tmp_path, monkeypatch):
    directory = _repo_with_split(tmp_path, monkeypatch)
    expected = directory / "spec.json", directory / "record.json"
    assert splits.DEFAULT_STRUCTURAL_SPLIT_NAME == "split_b"
    assert splits.structural_split_paths() == expected
    assert splits.structural_split_paths("split_b") == expected
    assert splits.select_structural_split("split_b") == "split_b"
    assert splits.active_structural_split_name() == "split_b"
    assert (
        splits.heldout_set_name()
        == splits.heldout_set_name("split_b")
        == "heldout_split_b"
    )


@pytest.mark.parametrize(
    "name", ["main", "b", "split_b2", "", "Split_B", "split-b", "../split_b"]
)
def test_unsupported_splits_are_rejected(name):
    for resolver in (
        splits.check_structural_split_name,
        splits.structural_split_paths,
        splits.select_structural_split,
        splits.heldout_set_name,
        splits.structural_split_record_identity,
    ):
        with pytest.raises(ValueError, match="Unknown split"):
            resolver(name)


def test_missing_specification_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "get_repo_root", lambda: tmp_path)
    with pytest.raises(FileNotFoundError, match="No split specification found"):
        splits.select_structural_split("split_b")


@pytest.mark.parametrize(
    "run_id,expected",
    [
        ("hpo-component_dirgnn-c02", "hpo-split_b-component_dirgnn-c02"),
        ("posthpo-arm-s0", "posthpo-split_b-arm-s0"),
        ("pg-plan", "pg-split_b-plan"),
        ("hpo", "hpo-split_b"),
    ],
)
def test_run_ids_preserve_the_split_b_namespace(run_id, expected):
    assert splits.split_run_id(run_id) == expected
    assert splits.split_run_id(run_id, "split_b") == expected


def test_record_identity_is_read_without_recomputing_it(tmp_path, monkeypatch):
    directory = _repo_with_split(tmp_path, monkeypatch)
    identity = "a" * 64
    (directory / "record.json").write_text(
        json.dumps({"split_identity_sha256": identity, "unrelated": "content"}),
        encoding="utf-8",
    )
    assert splits.structural_split_record_identity() == identity


@pytest.mark.parametrize(
    "record",
    [
        {},
        [],
        {"split_identity_sha256": ""},
        {"split_identity_sha256": "A" * 64},
        {"split_identity_sha256": "a" * 63},
        {"split_identity_sha256": 1},
    ],
)
def test_missing_or_malformed_record_identity_fails_closed(
    record, tmp_path, monkeypatch
):
    directory = _repo_with_split(tmp_path, monkeypatch)
    (directory / "record.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="valid split_identity_sha256"):
        splits.structural_split_record_identity()
