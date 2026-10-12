"""Tests for ``hpo_candidate_worker``."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from config.study import load_study_manifest
from mi.utils.structural_splits import DEFAULT_STRUCTURAL_SPLIT_NAME
from scripts import hpo_candidate_worker

ARM = "feature_attention_raw_component_dirgnn"
CONFIG_IDX = 2


@pytest.fixture(autouse=True)
def retained_split_identity(monkeypatch):
    monkeypatch.setattr(
        hpo_candidate_worker, "structural_split_record_identity", lambda _name: "a" * 64
    )
    monkeypatch.setattr(
        hpo_candidate_worker,
        "resolve_line_graph_hpo_case_resolution",
        lambda *args, **kwargs: SimpleNamespace(
            train_case_ids=["1"],
            val_case_ids=["3", "7"],
            full_case_bank_ids=["1", "3", "7"],
            split_manifest={},
        ),
    )


@pytest.fixture(name="manifest")
def _manifest():
    return load_study_manifest()


def test_candidate_result_dir_is_the_layout_the_plan_builder_reads(
    tmp_path: Path,
) -> None:
    path = hpo_candidate_worker.candidate_result_dir(
        tmp_path, arm_name="feature_attention_raw_component_dirgnn", config_idx=7
    )
    assert path == tmp_path / "feature_attention_raw_component_dirgnn" / "c07"


def test_publish_fold_checkpoints_copies_one_file_per_fold(tmp_path: Path) -> None:
    source_dir = tmp_path / "scratch"
    source_dir.mkdir()
    checkpoints = []
    for fold_index in range(5):
        source = source_dir / f"fold{fold_index}.pt"
        source.write_bytes(b"checkpoint")
        checkpoints.append(
            {
                "fold_index": fold_index,
                "path": str(source),
                "terminal_step": 100 * fold_index,
                "terminal_metric": 0.5 + fold_index / 100,
            }
        )
    destination = tmp_path / "result"
    destination.mkdir()
    published = hpo_candidate_worker.publish_fold_checkpoints(
        {"runs": [{"fold_terminal_checkpoints": checkpoints}]},
        fold_count=5,
        destination=destination,
    )
    assert [record["relative_path"] for record in published] == [
        f"fold{index}.pt" for index in range(5)
    ]
    assert all(
        (destination / record["relative_path"]).is_file() for record in published
    )
    assert published[2]["terminal_step"] == 200
    assert not any("path" in record for record in published)


def test_publish_fold_checkpoints_requires_every_fold(tmp_path: Path) -> None:
    destination = tmp_path / "result"
    destination.mkdir()
    with pytest.raises(hpo_candidate_worker.HPOWorkerError, match="exactly 5"):
        hpo_candidate_worker.publish_fold_checkpoints(
            {"runs": [{"fold_terminal_checkpoints": []}]},
            fold_count=5,
            destination=destination,
        )


def test_publish_fold_checkpoints_requires_the_saved_file(tmp_path: Path) -> None:
    destination = tmp_path / "result"
    destination.mkdir()
    checkpoints = [
        {"fold_index": index, "path": str(tmp_path / f"missing{index}.pt")}
        for index in range(2)
    ]
    with pytest.raises(
        hpo_candidate_worker.HPOWorkerError, match="no saved checkpoint"
    ):
        hpo_candidate_worker.publish_fold_checkpoints(
            {"runs": [{"fold_terminal_checkpoints": checkpoints}]},
            fold_count=2,
            destination=destination,
        )


def test_row_without_job_local_paths_drops_job_local_paths() -> None:
    row = {
        "config_idx": 6,
        "mean_best_metric": 0.8,
        "runs": [
            {
                "seed": 0,
                "best_metric": 0.8,
                "result_path": "/opt/gcl/job/output/hpo/results/config_006.json",
                "metrics_path": "/opt/gcl/job/output/hpo/runs/metrics.json",
                "fold_metrics_paths": ["/opt/gcl/job/output/hpo/runs/fold0.json"],
                "fold_runs": [{"fold_index": 0}],
                "fold_terminal_checkpoints": [{"path": "/opt/gcl/job/output/fold0.pt"}],
                "validation_case_results": [{"case_id": "1", "auroc": 0.8}],
            }
        ],
    }
    published = hpo_candidate_worker._row_without_job_local_paths(row)
    serialized = json.dumps(published)
    assert "/opt/gcl" not in serialized
    assert published["runs"][0]["validation_case_results"] == [
        {"case_id": "1", "auroc": 0.8}
    ]
    assert published["runs"][0]["best_metric"] == 0.8


def test_parser_requires_the_arm_and_config_index() -> None:
    args = hpo_candidate_worker.build_parser().parse_args(
        [
            "--study-arm-name",
            "feature_attention_raw_component_dirgnn",
            "--config-idx",
            "2",
        ]
    )
    assert args.study_arm_name == "feature_attention_raw_component_dirgnn"
    assert args.config_idx == 2
    assert args.seed == 0
    assert args.hpo_profile is None
    assert args.fold_index is None
    assert args.merge is False
    with pytest.raises(SystemExit):
        hpo_candidate_worker.build_parser().parse_args(["--config-idx", "2"])


def _shard_record(fold_index: int, *, output_dir: Path, files) -> dict[str, object]:
    return {
        "schema_version": 1,
        "manifest_id": "raw_graph_hpo",
        "hpo_profile": "screening",
        "arm_name": ARM,
        "backend": "dirgnn",
        "config_idx": CONFIG_IDX,
        "seed": 0,
        "fold_index": fold_index,
        "fold_count": 5,
        "split_name": DEFAULT_STRUCTURAL_SPLIT_NAME,
        "split_identity_sha256": "a" * 64,
        "best_metric": 0.8,
        "best_step": 250,
        "output_dir": str(output_dir),
        "files": list(files),
    }


def _write_shard(
    root: Path,
    fold_index: int,
    *,
    output_dir: Path,
    run_id: str | None = None,
    **overrides,
) -> Path:
    """Write the output of one fold task, which is fold.json and two files below output/."""
    shard_dir = hpo_candidate_worker.fold_shard_dir(
        root / (run_id or f"hpo-component_dirgnn-c02-f{fold_index}"),
        arm_name=ARM,
        config_idx=CONFIG_IDX,
        fold_index=fold_index,
    )
    files = [
        f"line_graph_hpo/dirgnn/fold_results/config_002_seed0_fold0{fold_index}.json",
        f"line_graph_hpo/dirgnn/runs/config_002_seed0/fold_0{fold_index}/model.pt",
    ]
    for relative in files:
        target = shard_dir / hpo_candidate_worker.FOLD_OUTPUT_DIRNAME / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"fold {fold_index} {relative}", encoding="utf-8")
    record = {
        **_shard_record(fold_index, output_dir=output_dir, files=files),
        **overrides,
    }
    shard_dir.mkdir(parents=True, exist_ok=True)
    (shard_dir / hpo_candidate_worker.FOLD_RECORD_FILENAME).write_text(
        json.dumps(record), encoding="utf-8"
    )
    return shard_dir


def test_fold_shard_dir_sits_beside_the_candidate_checkpoints(tmp_path: Path) -> None:
    assert (
        hpo_candidate_worker.fold_shard_dir(
            tmp_path, arm_name=ARM, config_idx=CONFIG_IDX, fold_index=3
        )
        == tmp_path / ARM / "c02" / "fold3"
    )


def test_load_fold_shards_finds_every_fold_below_the_staged_archives(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output" / "hpo"
    for fold_index in range(5):
        _write_shard(tmp_path / "input", fold_index, output_dir=output_dir)
    shards = hpo_candidate_worker.load_fold_shards(
        tmp_path / "input", arm_name=ARM, config_idx=CONFIG_IDX, seed=0, fold_count=5
    )
    assert sorted(shards) == [0, 1, 2, 3, 4]
    shard_dir, record = shards[3]
    assert shard_dir.name == "fold3"
    assert record["fold_index"] == 3
    assert record["files"][0].endswith("fold03.json")


def test_load_fold_shards_fails_closed_on_missing_duplicate_or_foreign_shards(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output" / "hpo"
    for fold_index in range(4):
        _write_shard(tmp_path / "missing", fold_index, output_dir=output_dir)
    with pytest.raises(
        hpo_candidate_worker.HPOWorkerError, match="missing for folds \\[4\\]"
    ):
        hpo_candidate_worker.load_fold_shards(
            tmp_path / "missing",
            arm_name=ARM,
            config_idx=CONFIG_IDX,
            seed=0,
            fold_count=5,
        )
    for fold_index in range(5):
        _write_shard(tmp_path / "duplicate", fold_index, output_dir=output_dir)
    _write_shard(
        tmp_path / "duplicate", 2, output_dir=output_dir, run_id="rerun-of-fold-2"
    )
    with pytest.raises(hpo_candidate_worker.HPOWorkerError, match="Two fold outputs"):
        hpo_candidate_worker.load_fold_shards(
            tmp_path / "duplicate",
            arm_name=ARM,
            config_idx=CONFIG_IDX,
            seed=0,
            fold_count=5,
        )
    for fold_index in range(5):
        _write_shard(tmp_path / "foreign", fold_index, output_dir=output_dir)
    _write_shard(
        tmp_path / "foreign",
        0,
        output_dir=output_dir,
        run_id="other-c11-f0",
        config_idx=11,
    )
    with pytest.raises(
        hpo_candidate_worker.HPOWorkerError, match="not to the setting being merged"
    ):
        hpo_candidate_worker.load_fold_shards(
            tmp_path / "foreign",
            arm_name=ARM,
            config_idx=CONFIG_IDX,
            seed=0,
            fold_count=5,
        )


@pytest.mark.parametrize(
    "mutation", ["missing_name", "foreign_name", "missing_identity", "foreign_identity"]
)
def test_load_fold_shards_refuses_unidentified_or_foreign_split(
    tmp_path, mutation
) -> None:
    output_dir = tmp_path / "output" / "hpo"
    shard = _write_shard(tmp_path / "input", 0, output_dir=output_dir)
    path = shard / hpo_candidate_worker.FOLD_RECORD_FILENAME
    record = json.loads(path.read_text(encoding="utf-8"))
    if mutation == "missing_name":
        del record["split_name"]
    elif mutation == "foreign_name":
        record["split_name"] = "main"
    elif mutation == "missing_identity":
        del record["split_identity_sha256"]
    else:
        record["split_identity_sha256"] = "b" * 64
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(hpo_candidate_worker.HPOWorkerError, match="split"):
        hpo_candidate_worker.load_fold_shards(
            tmp_path / "input",
            arm_name=ARM,
            config_idx=CONFIG_IDX,
            seed=0,
            fold_count=1,
        )


def test_restore_fold_shards_puts_every_file_back_below_the_output_root(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output" / "hpo"
    for fold_index in range(2):
        _write_shard(tmp_path / "input", fold_index, output_dir=output_dir)
    shards = hpo_candidate_worker.load_fold_shards(
        tmp_path / "input", arm_name=ARM, config_idx=CONFIG_IDX, seed=0, fold_count=2
    )
    hpo_candidate_worker.restore_fold_shards(shards, output_dir=output_dir)
    for fold_index in range(2):
        for relative in shards[fold_index][1]["files"]:
            restored = output_dir / relative
            assert (
                restored.read_text(encoding="utf-8") == f"fold {fold_index} {relative}"
            )


def test_restore_fold_shards_refuses_overwrites(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output" / "hpo"
    for fold_index in range(2):
        _write_shard(tmp_path / "input", fold_index, output_dir=output_dir)
    shards = hpo_candidate_worker.load_fold_shards(
        tmp_path / "input", arm_name=ARM, config_idx=CONFIG_IDX, seed=0, fold_count=2
    )
    hpo_candidate_worker.restore_fold_shards(shards, output_dir=output_dir)
    with pytest.raises(hpo_candidate_worker.HPOWorkerError, match="would overwrite"):
        hpo_candidate_worker.restore_fold_shards(shards, output_dir=output_dir)


def test_restore_fold_shards_relocates_artifacts_and_preserves_history(tmp_path):
    original_root = tmp_path / "original-allocation" / "hpo"
    output_dir = tmp_path / "merge-allocation" / "hpo"
    shard_dir = tmp_path / "shard"
    files = ["fold.json", "run/metrics.json", "run/model.pt"]
    checkpoint = {
        "path": str(original_root / files[2]),
        "output_relative_path": files[2],
        "best_step": 250,
        "best_metric": 0.8,
    }
    history = [{"step": 250, "metrics": {"auroc": 0.8, "bce": 0.3}}]
    artifacts = {
        files[0]: {
            "result_path": str(original_root / files[0]),
            "metrics_path": str(original_root / files[1]),
            "checkpoint_path": str(original_root / files[2]),
            "terminal_checkpoint": checkpoint,
            "fold_run": {
                "metrics_path": str(original_root / files[1]),
                "checkpoint_path": str(original_root / files[2]),
                "terminal_checkpoint": checkpoint,
            },
        },
        files[1]: {
            "metrics_path": str(original_root / files[1]),
            "checkpoint_path": str(original_root / files[2]),
            "train_history": history,
            "validation_history": history,
            "best_step": 250,
            "best_metric": 0.8,
            "trainer_config": {"feature_bank_root": str(original_root / "features")},
        },
    }
    for relative, artifact in artifacts.items():
        target = shard_dir / "output" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(artifact))
    (shard_dir / "output" / files[2]).write_bytes(b"retained-checkpoint")
    record = _shard_record(0, output_dir=original_root, files=files)
    hpo_candidate_worker.restore_fold_shards(
        {0: (shard_dir, record)}, output_dir=output_dir
    )
    restored = json.loads((output_dir / files[0]).read_text())
    for row in (restored, restored["fold_run"]):
        assert row["metrics_path"] == str(output_dir / files[1])
        assert row["checkpoint_path"] == str(output_dir / files[2])
        assert row["terminal_checkpoint"] == {
            **checkpoint,
            "path": str(output_dir / files[2]),
        }
    metrics = json.loads((output_dir / files[1]).read_text())
    assert metrics == {
        **artifacts[files[1]],
        "metrics_path": str(output_dir / files[1]),
        "checkpoint_path": str(output_dir / files[2]),
    }
    assert (output_dir / files[2]).read_bytes() == b"retained-checkpoint"
    assert not original_root.exists()


@pytest.mark.parametrize("relative", ("../outside.pt", "/outside.pt"))
def test_restore_fold_shards_rejects_paths_outside_the_inventory(tmp_path, relative):
    record = _shard_record(0, output_dir=tmp_path / "old", files=[relative])
    with pytest.raises(
        hpo_candidate_worker.HPOWorkerError, match="Invalid fold file path"
    ):
        hpo_candidate_worker.restore_fold_shards(
            {0: (tmp_path, record)}, output_dir=tmp_path / "new"
        )


@pytest.mark.parametrize("checkpoint_path", ("../outside.pt", "unlisted.pt"))
def test_relocation_rejects_unstaged_checkpoint_references(tmp_path, checkpoint_path):
    payload = {"checkpoint_path": str(tmp_path / "old" / checkpoint_path)}
    with pytest.raises(hpo_candidate_worker.HPOWorkerError, match="outside|absent"):
        hpo_candidate_worker._relocate_artifact_references(
            payload,
            recorded_root=tmp_path / "old",
            output_dir=tmp_path / "new",
            inventory={Path("model.pt")},
        )


def _fake_grid_engine(
    tmp_path: Path,
    monkeypatch,
    *,
    failed: bool = False,
    incomplete_scores: bool = False,
):
    """Replace the hyperparameter search with a fake that writes the outputs of one fold task."""
    output_dir = tmp_path / "output" / "hpo"
    monkeypatch.setattr(
        hpo_candidate_worker, "get_output_dir", lambda: tmp_path / "output"
    )
    monkeypatch.setattr(
        hpo_candidate_worker, "get_result_dir", lambda: tmp_path / "result"
    )
    seen: list[dict] = []

    def _run(**kwargs):
        seen.append(kwargs)
        fold_index = kwargs["fold_index"]
        manifest = load_study_manifest()
        arm = manifest.arm(kwargs["study_arm_name"])
        result_path = hpo_candidate_worker.line_graph_hpo_fold_result_path(
            output_dir,
            arm.grid,
            CONFIG_IDX,
            0,
            fold_index,
            search_profile="full",
        )
        run_dir = (
            result_path.parent.parent
            / "runs"
            / "config_002_seed0"
            / f"fold_0{fold_index}"
        )
        run_dir.mkdir(parents=True)
        (run_dir / "model.pt").write_bytes(b"weights")
        (run_dir / "metrics.json").write_text("{}", encoding="utf-8")
        payload = {
            "fold_index": fold_index,
            "best_metric": 0.75,
            "best_step": 500,
            "protocol": {"split_identity_sha256": "a" * 64},
            "fold_run": {"metrics_path": str(run_dir / "metrics.json")},
        }
        payload["fold_run"]["val_case_ids"] = ["3", "7"]
        score_dir = output_dir / "validation_scores" / "c02" / f"fold_{fold_index:02d}"
        score_dir.mkdir(parents=True)
        step = kwargs["validation_score_export_step"] or 1000
        records = [
            {"case_id": case_id}
            for case_id in (["3"] if incomplete_scores else ["3", "7"])
        ]
        (score_dir / f"step_{step:04d}.json").write_text(json.dumps(records))
        if failed:
            payload["error"] = "CUDA out of memory"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(hpo_candidate_worker, "run_line_graph_grid_point", _run)
    return (output_dir, seen)


def test_run_fold_shard_publishes_the_fold_files_relative_to_the_output_root(
    tmp_path: Path, monkeypatch, manifest
) -> None:
    output_dir, seen = _fake_grid_engine(tmp_path, monkeypatch)
    record = hpo_candidate_worker.run_fold_shard(
        manifest_path=str(hpo_candidate_worker.DEFAULT_STUDY_MANIFEST_PATH),
        hpo_profile="screening",
        arm_name=ARM,
        config_idx=CONFIG_IDX,
        seed=0,
        fold_index=3,
    )
    assert seen[0]["fold_index"] == 3
    shard_dir = tmp_path / "result" / ARM / "c02" / "fold3"
    assert json.loads((shard_dir / "fold.json").read_text(encoding="utf-8")) == record
    assert (record["arm_name"], record["config_idx"], record["fold_index"]) == (
        ARM,
        CONFIG_IDX,
        3,
    )
    assert record["fold_count"] == manifest.fold_count
    assert record["output_dir"] == str(output_dir)
    assert record["best_metric"] == 0.75
    assert (record["split_name"], record["split_identity_sha256"]) == (
        DEFAULT_STRUCTURAL_SPLIT_NAME,
        "a" * 64,
    )
    assert seen[0]["max_steps"] == 1000
    assert len(record["files"]) == 4
    for relative in record["files"]:
        assert not Path(relative).is_absolute()
        assert (shard_dir / "output" / relative).is_file()
        assert (output_dir / relative).is_file()
    assert any(relative.endswith("model.pt") for relative in record["files"])
    assert any(relative.endswith("fold03.json") for relative in record["files"])


def test_run_fold_shard_publishes_selected_step_scores(tmp_path: Path, monkeypatch):
    output_dir, seen = _fake_grid_engine(tmp_path, monkeypatch)
    record = hpo_candidate_worker.run_fold_shard(
        manifest_path=str(hpo_candidate_worker.DEFAULT_STUDY_MANIFEST_PATH),
        hpo_profile="screening",
        arm_name=ARM,
        config_idx=CONFIG_IDX,
        seed=0,
        fold_index=3,
        validation_score_export_step=500,
    )
    assert seen[0]["validation_score_export_step"] == 500
    assert seen[0]["max_steps"] == 500
    assert record["validation_score_export_step"] == 500
    relative = "validation_scores/c02/fold_03/step_0500.json"
    assert relative in record["files"]
    assert (output_dir / relative).is_file()
    assert (tmp_path / "result" / ARM / "c02" / "fold3" / "output" / relative).is_file()


@pytest.mark.parametrize(
    "overrides, expected",
    [({}, (20, 10)), ({"max_steps": 5, "eval_every_steps": 1}, (5, 1))],
)
def test_memory_check_uses_its_short_schedule(
    tmp_path, monkeypatch, manifest, overrides, expected
):
    seen = {}
    monkeypatch.setattr(
        hpo_candidate_worker,
        "run_line_graph_grid_point",
        lambda **kwargs: seen.update(kwargs) or {},
    )
    hpo_candidate_worker._run_grid_candidate(
        manifest,
        manifest.arm(ARM),
        output_dir=tmp_path,
        config_idx=CONFIG_IDX,
        seed=0,
        memory_check=True,
        **overrides,
    )
    assert (seen["max_steps"], seen["eval_every_steps"]) == expected
    assert seen["memory_check"] is True


def test_run_fold_shard_refuses_incomplete_score_export(tmp_path: Path, monkeypatch):
    _fake_grid_engine(tmp_path, monkeypatch, incomplete_scores=True)
    with pytest.raises(
        hpo_candidate_worker.HPOWorkerError, match="do not cover every validation case"
    ):
        hpo_candidate_worker.run_fold_shard(
            manifest_path=str(hpo_candidate_worker.DEFAULT_STUDY_MANIFEST_PATH),
            hpo_profile="screening",
            arm_name=ARM,
            config_idx=CONFIG_IDX,
            seed=0,
            fold_index=3,
            validation_score_export_step=500,
        )


def test_run_fold_shard_refuses_a_fold_the_grid_engine_reports_as_failed(
    tmp_path: Path, monkeypatch
) -> None:
    _fake_grid_engine(tmp_path, monkeypatch, failed=True)
    with pytest.raises(hpo_candidate_worker.HPOWorkerError, match="CUDA out of memory"):
        hpo_candidate_worker.run_fold_shard(
            manifest_path=str(hpo_candidate_worker.DEFAULT_STUDY_MANIFEST_PATH),
            hpo_profile="screening",
            arm_name=ARM,
            config_idx=CONFIG_IDX,
            seed=0,
            fold_index=1,
        )
    assert not (tmp_path / "result").exists()
    with pytest.raises(hpo_candidate_worker.HPOWorkerError, match="outside the range"):
        hpo_candidate_worker.run_fold_shard(
            manifest_path=str(hpo_candidate_worker.DEFAULT_STUDY_MANIFEST_PATH),
            hpo_profile="screening",
            arm_name=ARM,
            config_idx=CONFIG_IDX,
            seed=0,
            fold_index=9,
        )


@pytest.mark.parametrize("mode", ["default", "merge"])
def test_candidate_routes_publish_checkpoints_and_existing_histories(
    tmp_path: Path, monkeypatch, manifest, mode
) -> None:
    output_dir = tmp_path / "output" / "hpo"
    for fold_index in range(manifest.fold_count):
        _write_shard(tmp_path / "input", fold_index, output_dir=output_dir)
    monkeypatch.setattr(
        hpo_candidate_worker, "get_output_dir", lambda: tmp_path / "output"
    )
    monkeypatch.setattr(
        hpo_candidate_worker, "get_result_dir", lambda: tmp_path / "result"
    )
    monkeypatch.setattr(
        hpo_candidate_worker, "get_data_dir", lambda: tmp_path / "input"
    )
    arm = manifest.arm(ARM)
    seen: list[dict] = []

    def _run(**kwargs):
        seen.append(kwargs)
        for fold_index in range(manifest.fold_count):
            checkpoint = (
                output_dir
                / "line_graph_hpo"
                / "dirgnn"
                / "runs"
                / "config_002_seed0"
                / f"fold_0{fold_index}"
                / "model.pt"
            )
            if mode == "merge":
                assert checkpoint.is_file()
            else:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_bytes(
                    f"fold {fold_index} line_graph_hpo/dirgnn/runs/config_002_seed0/fold_0{fold_index}/model.pt".encode()
                )
            (checkpoint.parent / "metrics.json").write_text(
                json.dumps(
                    {
                        "train_history": [{"step": 50, "loss": fold_index + 0.1}],
                        "validation_history": [
                            {"step": 50, "auroc": 0.5 + fold_index / 10}
                        ],
                    }
                ),
                encoding="utf-8",
            )
        result_path = hpo_candidate_worker.line_graph_hpo_result_path(
            output_dir,
            arm.grid,
            CONFIG_IDX,
            0,
            search_profile="full",
        )
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text("{}", encoding="utf-8")
        (result_path.parent / "grouped_metrics.json").write_text(
            json.dumps(
                {
                    "train_history": [{"step": 50, "loss": 2.1}],
                    "validation_history": [{"step": 50, "auroc": 0.7}],
                }
            ),
            encoding="utf-8",
        )
        score_dir = output_dir / "validation_scores"
        score_dir.mkdir(parents=True)
        (score_dir / "step_0050.json").write_text("[]")
        return {}

    def _validate(result_path, **kwargs):
        assert kwargs["arm_name"] == ARM
        assert kwargs["config_idx"] == CONFIG_IDX
        assert kwargs["seed"] == 0
        checkpoints = [
            {
                "fold_index": fold_index,
                "path": str(
                    output_dir
                    / "line_graph_hpo"
                    / "dirgnn"
                    / "runs"
                    / "config_002_seed0"
                    / f"fold_0{fold_index}"
                    / "model.pt"
                ),
                "best_step": 250,
                "best_metric": 0.8,
            }
            for fold_index in range(manifest.fold_count)
        ]
        return {
            "config_idx": CONFIG_IDX,
            "mean_best_metric": 0.8,
            "selected_common_step": 250,
            "protocol": {
                "split_identity_sha256": "a" * 64,
                "selection_metric": "official_interpbench_promoted_edge_auroc",
            },
            "runs": [
                {
                    "seed": 0,
                    "fold_terminal_checkpoints": checkpoints,
                    "metrics_path": str(result_path.parent / "grouped_metrics.json"),
                    "fold_runs": [
                        {
                            "fold_index": item["fold_index"],
                            "metrics_path": str(
                                Path(item["path"]).parent / "metrics.json"
                            ),
                        }
                        for item in checkpoints
                    ],
                }
            ],
        }

    monkeypatch.setattr(
        hpo_candidate_worker,
        "aggregate_line_graph_hpo_fold_results"
        if mode == "merge"
        else "run_line_graph_grid_point",
        _run,
    )
    monkeypatch.setattr(hpo_candidate_worker, "validated_candidate_row", _validate)
    execute = (
        hpo_candidate_worker.merge_candidate
        if mode == "merge"
        else hpo_candidate_worker.run_candidate
    )
    summary = execute(
        manifest_path=str(hpo_candidate_worker.DEFAULT_STUDY_MANIFEST_PATH),
        hpo_profile="screening",
        arm_name=ARM,
        config_idx=CONFIG_IDX,
        seed=0,
    )
    assert len(seen) == 1
    assert seen[0]["study_arm_name"] == ARM
    assert seen[0]["config_idx"] == CONFIG_IDX
    assert seen[0]["modular_selection"] == arm.modular_selection
    destination = tmp_path / "result" / ARM / "c02"
    published = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
    assert published == summary
    assert published["arm_name"] == ARM
    assert published["config_idx"] == CONFIG_IDX
    assert published["memory_check"] is False
    assert (published["split_name"], published["split_identity_sha256"]) == (
        DEFAULT_STRUCTURAL_SPLIT_NAME,
        "a" * 64,
    )
    assert [
        item["relative_path"] for item in published["fold_terminal_checkpoints"]
    ] == [f"fold{index}.pt" for index in range(manifest.fold_count)]
    assert all(
        (destination / f"fold{index}.pt").read_bytes()
        == f"fold {index} line_graph_hpo/dirgnn/runs/config_002_seed0/fold_0{index}/model.pt".encode()
        for index in range(manifest.fold_count)
    )
    assert "fold_terminal_checkpoints" not in published["row"]["runs"][0]
    histories = published["history_artifacts"]
    assert histories["grouped_metrics"] == "grouped_cv_metrics.json"
    result_path = hpo_candidate_worker.line_graph_hpo_result_path(
        output_dir,
        arm.grid,
        CONFIG_IDX,
        0,
        search_profile="full",
    )
    assert (destination / histories["grouped_metrics"]).read_bytes() == (
        result_path.parent / "grouped_metrics.json"
    ).read_bytes()
    assert [item["fold_index"] for item in histories["fold_metrics"]] == list(range(5))
    for item in histories["fold_metrics"]:
        assert not Path(item["relative_path"]).is_absolute()
        original = (
            output_dir
            / "line_graph_hpo"
            / "dirgnn"
            / "runs"
            / "config_002_seed0"
            / f"fold_0{item['fold_index']}"
            / "metrics.json"
        )
        assert (
            destination / item["relative_path"]
        ).read_bytes() == original.read_bytes()


def test_parser_keeps_the_modes_apart() -> None:
    parser = hpo_candidate_worker.build_parser()
    common = ["--study-arm-name", ARM, "--config-idx", "2"]
    assert parser.parse_args([*common, "--fold-index", "3"]).fold_index == 3
    assert parser.parse_args([*common, "--merge"]).merge is True
    with pytest.raises(SystemExit):
        parser.parse_args([*common, "--fold-index", "3", "--merge"])
    with pytest.raises(
        hpo_candidate_worker.HPOWorkerError,
        match="cannot be combined with --fold-index",
    ):
        hpo_candidate_worker.main([*common, "--memory-check", "--fold-index", "0"])
