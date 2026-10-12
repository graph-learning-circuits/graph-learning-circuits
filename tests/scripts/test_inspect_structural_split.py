from __future__ import annotations

import json
import sys
from types import SimpleNamespace

from mi.utils.structural_splits import DEFAULT_STRUCTURAL_SPLIT_NAME
from scripts import inspect_structural_split
from scripts.inspect_structural_split import (
    build_structural_split_audit,
    format_structural_split_audit,
)

DROPPED_CASE_REASON = (
    "released model does not reach its SIIT early-stop accuracy threshold on the "
    "maintained program"
)


def _manifest():
    return SimpleNamespace(
        split_identity_sha256="a" * 64,
        test_case_ids=("3", "8"),
        held_out_skeleton_ids=("s3", "s8"),
        trainval_case_ids=("2", "7"),
        excluded_case_ids=("24",),
        dropped_case_ids=("31", "138"),
        dropped_case_reason=DROPPED_CASE_REASON,
        hard_link_edges=(
            {
                "relation": "source_skeleton",
                "left_case_id": "2",
                "right_case_id": "7",
            },
            {
                "relation": "certified_behavior_zero",
                "left_case_id": "8",
                "right_case_id": "24",
            },
        ),
        behavior_distance={
            "version": 1,
            "seed": 4065852539,
            "sample_size": 8192,
            "stability_prefix_size": 4096,
            "family_wise_alpha": 0.05,
            "empirical_pair_count": 6000,
        },
        folds=(
            SimpleNamespace(fold_index=0, val_case_ids=("2",), val_group_ids=("2",)),
            SimpleNamespace(fold_index=1, val_case_ids=("7",), val_group_ids=("7",)),
        ),
    )


def test_audit_reports_every_membership_of_the_record() -> None:
    record = _manifest()
    audit = build_structural_split_audit(
        record,
        split_spec={"name": "corrected", "version": 3},
    )
    assert audit["split_identity_sha256"] == record.split_identity_sha256
    assert audit["held_out_case_ids"] == list(record.test_case_ids)
    assert audit["held_out_skeleton_ids"] == list(record.held_out_skeleton_ids)
    assert audit["trainval_case_ids"] == list(record.trainval_case_ids)
    assert audit["excluded_case_ids"] == list(record.excluded_case_ids)
    assert audit["dropped_case_ids"] == list(record.dropped_case_ids)
    assert audit["dropped_case_reason"] == record.dropped_case_reason
    assert audit["hard_link_relation_counts"] == {
        "certified_behavior_zero": 1,
        "source_skeleton": 1,
    }
    assert "held_out_family_names" not in audit


def test_plain_text_includes_identity_counts_and_ordered_fold_memberships() -> None:
    record = _manifest()
    audit = build_structural_split_audit(
        record,
        split_spec={"name": "corrected", "version": 3},
    )
    rendered = format_structural_split_audit(audit)
    assert f"split_identity_sha256={record.split_identity_sha256}" in rendered
    assert "held_out_case_ids=" + ", ".join(record.test_case_ids) in rendered
    assert "dropped_case_ids=" + ", ".join(record.dropped_case_ids) in rendered
    assert f"dropped_case_reason={record.dropped_case_reason}" in rendered
    assert (
        "counts="
        f"trainval:{len(record.trainval_case_ids)} "
        f"test:{len(record.test_case_ids)} "
        f"excluded:{len(record.excluded_case_ids)} "
        f"dropped:{len(record.dropped_case_ids)}"
    ) in rendered
    for fold in record.folds:
        assert (
            f"fold_{fold.fold_index}_val_case_ids=" + ", ".join(fold.val_case_ids)
        ) in rendered


def test_default_cli_reads_the_existing_record_without_rebuilding(
    monkeypatch,
    capsys,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        inspect_structural_split,
        "load_structural_split_spec",
        lambda: {"name": "corrected", "version": 3},
    )
    monkeypatch.setattr(
        inspect_structural_split,
        "load_structural_program_split_record",
        lambda: calls.append("load") or _manifest(),
    )
    monkeypatch.setattr(
        inspect_structural_split,
        "build_staged_structural_program_split_manifest",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("Default inspection must not rebuild the split.")
        ),
    )
    monkeypatch.setattr(sys, "argv", ["inspect_structural_split.py", "--json"])

    inspect_structural_split.main()

    assert calls == ["load"]
    printed = json.loads(capsys.readouterr().out)
    assert printed["split_identity_sha256"] == _manifest().split_identity_sha256
    assert printed["dropped_case_ids"] == list(_manifest().dropped_case_ids)


def test_cli_selects_the_requested_split_before_reading_anything(
    monkeypatch,
    capsys,
) -> None:
    """Check the split name before reading the split specification or record."""
    calls: list[str] = []
    monkeypatch.setattr(
        inspect_structural_split,
        "select_structural_split",
        lambda name: calls.append(f"select {name}") or name,
    )
    monkeypatch.setattr(
        inspect_structural_split,
        "load_structural_split_spec",
        lambda: calls.append("spec") or {"name": "b_spec", "version": 4},
    )
    monkeypatch.setattr(
        inspect_structural_split,
        "load_structural_program_split_record",
        lambda: calls.append("record") or _manifest(),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inspect_structural_split.py",
            "--split",
            DEFAULT_STRUCTURAL_SPLIT_NAME,
            "--json",
        ],
    )

    inspect_structural_split.main()

    assert calls == [f"select {DEFAULT_STRUCTURAL_SPLIT_NAME}", "spec", "record"]
    assert json.loads(capsys.readouterr().out)["split_spec_name"] == "b_spec"


def test_build_record_cli_writes_to_the_requested_path(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    manifest = _manifest()
    calls: list[object] = []
    spec = {"name": "corrected", "version": 3}
    destination = tmp_path / "interpbench_structural_split_record.json"
    monkeypatch.setattr(
        inspect_structural_split,
        "load_structural_split_spec",
        lambda: spec,
    )
    monkeypatch.setattr(
        inspect_structural_split,
        "build_staged_structural_program_split_manifest",
        lambda: calls.append("build") or manifest,
    )
    monkeypatch.setattr(
        inspect_structural_split,
        "write_split_record",
        lambda value, path: calls.append(("write", value, path)) or manifest,
    )
    monkeypatch.setattr(
        inspect_structural_split,
        "load_structural_program_split_record",
        lambda: (_ for _ in ()).throw(
            AssertionError("Building the record must not read the existing one.")
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inspect_structural_split.py",
            "--build-record",
            "--output",
            str(destination),
        ],
    )

    inspect_structural_split.main()

    assert calls == ["build", ("write", manifest, destination)]
    assert f"split_identity_sha256={manifest.split_identity_sha256}" in (
        capsys.readouterr().out
    )


def test_build_record_defaults_to_the_result_root_inside_a_job(
    monkeypatch,
    tmp_path,
) -> None:
    result_root = tmp_path / "result"
    monkeypatch.setenv("MI_RESULT_ROOT", str(result_root))

    assert inspect_structural_split.default_record_output_path() == (
        result_root.resolve() / "interpbench_structural_split_record.json"
    )


def test_build_record_defaults_to_the_repository_record_outside_a_job(
    monkeypatch,
) -> None:
    monkeypatch.delenv("MI_RESULT_ROOT", raising=False)

    assert (
        inspect_structural_split.default_record_output_path()
        == (inspect_structural_split.structural_split_paths()[1])
    )
    assert inspect_structural_split.default_record_output_path().parts[-4:] == (
        "config",
        "splits",
        DEFAULT_STRUCTURAL_SPLIT_NAME,
        "record.json",
    )
