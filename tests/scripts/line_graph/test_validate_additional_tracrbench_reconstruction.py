from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mi.data.interpbench_case_adapter import ArtifactOnlyTaskMatchError
from scripts.line_graph.validate_additional_tracrbench_reconstruction import main


def test_validate_additional_tracrbench_reconstruction_writes_manifest(
    tmp_path,
    monkeypatch,
    capsys,
):
    output_path = tmp_path / "validation.json"

    monkeypatch.setattr(
        "scripts.line_graph.validate_additional_tracrbench_reconstruction.load_interpbench_task",
        lambda case_id, device="cpu": SimpleNamespace(case_id=case_id, device=device),
    )
    monkeypatch.setattr(
        "scripts.line_graph.validate_additional_tracrbench_reconstruction.validate_artifact_only_additional_tracrbench_case",
        lambda case_id, **_kwargs: SimpleNamespace(
            case_id=case_id,
            task_name=f"task_{case_id}",
            categorical=True,
            evaluated_examples=32,
            exact_example_accuracy=1.0,
            token_accuracy=1.0,
            required_examples=66,
            unique_examples_available=64,
            replacement_examples_available=66,
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "validate_additional_tracrbench_reconstruction.py",
            "--case-id",
            "132",
            "--case-id",
            "173",
            "--output-path",
            str(output_path),
        ],
    )

    main()

    payload = json.loads(output_path.read_text())
    stdout_payload = json.loads(capsys.readouterr().out)
    assert payload["validated_case_ids"] == ["132", "173"]
    assert payload["failed_case_ids"] == []
    assert payload["results"]["132"]["task_name"] == "task_132"
    assert stdout_payload["n_validated"] == 2


def test_validate_additional_tracrbench_reconstruction_fails_closed_by_default(
    tmp_path,
    monkeypatch,
):
    output_path = tmp_path / "validation.json"

    monkeypatch.setattr(
        "scripts.line_graph.validate_additional_tracrbench_reconstruction.load_interpbench_task",
        lambda case_id, device="cpu": SimpleNamespace(case_id=case_id, device=device),
    )

    def _validate(case_id, **_kwargs):
        if case_id == "132":
            raise ArtifactOnlyTaskMatchError(
                "bad mapping",
                top_candidates=[
                    {
                        "task_name": "candidate_a",
                        "exact_example_accuracy": 0.7,
                    }
                ],
            )
        return SimpleNamespace(
            case_id=case_id,
            task_name=f"task_{case_id}",
            categorical=True,
            evaluated_examples=32,
            exact_example_accuracy=1.0,
            token_accuracy=1.0,
            required_examples=66,
            unique_examples_available=64,
            replacement_examples_available=66,
        )

    monkeypatch.setattr(
        "scripts.line_graph.validate_additional_tracrbench_reconstruction.validate_artifact_only_additional_tracrbench_case",
        _validate,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "validate_additional_tracrbench_reconstruction.py",
            "--case-id",
            "132",
            "--case-id",
            "173",
            "--output-path",
            str(output_path),
        ],
    )

    try:
        main()
        raise AssertionError("Expected validation failure to exit")
    except SystemExit as exc:
        assert int(exc.code) == 1

    payload = json.loads(output_path.read_text())
    assert payload["validated_case_ids"] == ["173"]
    assert payload["failed_case_ids"] == ["132"]
    assert payload["results"]["132"]["status"] == "error"
    assert payload["results"]["132"]["top_candidates"][0]["task_name"] == "candidate_a"


def test_validate_additional_tracrbench_reconstruction_canonical_defaults_to_separate_manifest(
    tmp_path,
    monkeypatch,
):
    maintained_manifest_path = tmp_path / "additional_tracrbench_validation.json"
    canonical_manifest_path = tmp_path / "additional_tracrbench_validation_canonical.json"

    monkeypatch.setattr(
        "scripts.line_graph.validate_additional_tracrbench_reconstruction.get_additional_tracrbench_validation_manifest_path",
        lambda: maintained_manifest_path,
    )
    monkeypatch.setattr(
        "scripts.line_graph.validate_additional_tracrbench_reconstruction.load_interpbench_task",
        lambda case_id, device="cpu": SimpleNamespace(case_id=case_id, device=device),
    )
    monkeypatch.setattr(
        "scripts.line_graph.validate_additional_tracrbench_reconstruction.validate_artifact_only_additional_tracrbench_case",
        lambda case_id, **_kwargs: SimpleNamespace(
            case_id=case_id,
            task_name=f"task_{case_id}",
            categorical=True,
            resolution_mode="canonical",
            evaluated_examples=32,
            exact_example_accuracy=0.25,
            token_accuracy=0.5,
            required_examples=66,
            unique_examples_available=64,
            replacement_examples_available=66,
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "validate_additional_tracrbench_reconstruction.py",
            "--case-id",
            "132",
            "--resolution-mode",
            "canonical",
        ],
    )

    main()

    assert not maintained_manifest_path.exists()
    assert canonical_manifest_path.exists()
    payload = json.loads(canonical_manifest_path.read_text())
    assert payload["validated_case_ids"] == ["132"]


def test_validate_additional_tracrbench_reconstruction_rejects_canonical_write_to_maintained_manifest(
    tmp_path,
    monkeypatch,
):
    maintained_manifest_path = tmp_path / "additional_tracrbench_validation.json"

    monkeypatch.setattr(
        "scripts.line_graph.validate_additional_tracrbench_reconstruction.get_additional_tracrbench_validation_manifest_path",
        lambda: maintained_manifest_path,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "validate_additional_tracrbench_reconstruction.py",
            "--case-id",
            "132",
            "--resolution-mode",
            "canonical",
            "--output-path",
            str(maintained_manifest_path),
        ],
    )

    with pytest.raises(SystemExit, match="must not write to the maintained strict manifest"):
        main()
