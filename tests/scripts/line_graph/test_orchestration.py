from __future__ import annotations

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    INTERPBENCH_RAW_FEATURE_VERSION,
    write_feature_bank_manifest,
)
from scripts.line_graph import orchestration


def _manifest(
    case_id: str,
    pools: tuple[FeatureBankPool, ...],
) -> FeatureBankCaseManifest:
    return FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id=case_id,
        feature_version=INTERPBENCH_RAW_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=2,
            num_edges=1,
        ),
        shards=tuple(
            FeatureBankShard(
                pool=pool,
                relative_path=f"{pool.value}.pt",
                example_count=1,
                tensors=(),
            )
            for pool in pools
        ),
        metadata={},
    )


def test_incomplete_interpbench_cases_require_every_requested_pool(
    tmp_path,
) -> None:
    layout = FeatureBankLayout(tmp_path)
    write_feature_bank_manifest(
        layout,
        _manifest(
            "complete",
            (
                FeatureBankPool.TRAIN_SUPPORT,
                FeatureBankPool.VAL_SUPPORT,
            ),
        ),
    )
    write_feature_bank_manifest(
        layout,
        _manifest(
            "partial",
            (FeatureBankPool.TRAIN_SUPPORT,),
        ),
    )

    assert orchestration.get_incomplete_interpbench_feature_bank_cases(
        str(tmp_path),
        ["missing", "partial", "complete"],
        pools=("train_support", "val_support"),
    ) == [("missing",), ("partial",)]


def test_incomplete_interpbench_cases_treat_malformed_manifest_as_missing(
    tmp_path,
) -> None:
    layout = FeatureBankLayout(tmp_path)
    path = layout.manifest_path("interpbench", "broken")
    path.parent.mkdir(parents=True)
    path.write_text("{not-json", encoding="utf-8")

    assert orchestration.get_incomplete_interpbench_feature_bank_cases(
        str(tmp_path),
        ["broken"],
        pools=("train_support",),
    ) == [("broken",)]


def test_submit_interpbench_phase_returns_without_scheduler_when_complete(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        orchestration,
        "get_incomplete_interpbench_feature_bank_cases",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        orchestration,
        "submit_slurm_array",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("complete phase must not submit")
        ),
    )

    assert orchestration.submit_interpbench_feature_bank_phase(
        "feature-bank",
        str(tmp_path),
        ["3"],
    ) == (None, 0)


def test_submit_interpbench_phase_uses_shared_array_submitter(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        orchestration,
        "get_incomplete_interpbench_feature_bank_cases",
        lambda *_args, **_kwargs: [("3",), ("4",)],
    )
    monkeypatch.setattr(
        orchestration,
        "submit_slurm_array",
        lambda **kwargs: (
            captured.update(kwargs),
            ("123", len(kwargs["tasks"])),
        )[1],
    )

    result = orchestration.submit_interpbench_feature_bank_phase(
        "feature-bank",
        str(tmp_path),
        ["3", "4"],
        device="cuda:0",
        batch_size=4,
        train_query_size=31,
        val_query_size=29,
        train_support_size=7,
        val_support_size=11,
        time_limit="00:30:00",
        mem="16G",
        dry_run=True,
        dependency_job_ids=["11"],
        qos="normal",
        partition="test",
        max_parallel_tasks=2,
    )

    assert result == ("123", 2)
    assert captured["tasks"] == [("3",), ("4",)]
    assert captured["field_names"] == ["case_id"]
    assert captured["phase"] == "feature-bank"
    assert captured["script_module"] == (
        "scripts.line_graph.precompute_interpbench_feature_bank"
    )
    assert captured["gres"] == "gpu:1"
    assert captured["qos"] == "normal"
    assert captured["partition"] == "test"
    assert captured["max_parallel_tasks"] == 2
    assert captured["extra_cli_flags"] == (
        "--device cuda:0 --batch-size 4 --train-query-size 31 "
        "--val-query-size 29 --train-support-size 7 "
        "--val-support-size 11 "
        f"--feature-version {INTERPBENCH_RAW_FEATURE_VERSION}"
    )


def test_submit_interpbench_phase_rejects_retired_feature_version_before_discovery(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        orchestration,
        "get_incomplete_interpbench_feature_bank_cases",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("retired versions must fail before discovery")
        ),
    )

    try:
        orchestration.submit_interpbench_feature_bank_phase(
            "feature-bank",
            str(tmp_path),
            ["3"],
            feature_version="interpbench_raw_v1",
        )
    except ValueError as exc:
        assert "Retired feature_version" in str(exc)
    else:
        raise AssertionError("retired feature version was accepted")


def test_run_interpbench_phase_waits_once_and_rechecks(
    tmp_path,
    monkeypatch,
) -> None:
    discovery_results = iter(
        [
            [("3",)],
            [],
        ]
    )
    wait_calls: list[tuple[str, int]] = []
    monkeypatch.setattr(
        orchestration,
        "get_incomplete_interpbench_feature_bank_cases",
        lambda *_args, **_kwargs: next(discovery_results),
    )
    monkeypatch.setattr(
        orchestration,
        "submit_interpbench_feature_bank_phase",
        lambda *_args, **_kwargs: ("123", 1),
    )
    monkeypatch.setattr(
        orchestration,
        "wait_for_job",
        lambda job_id, interval: wait_calls.append((job_id, interval)),
    )

    assert orchestration.run_interpbench_feature_bank_phase(
        "feature-bank",
        str(tmp_path),
        ["3"],
        max_retries=0,
        check_interval=7,
    )
    assert wait_calls == [("123", 7)]
