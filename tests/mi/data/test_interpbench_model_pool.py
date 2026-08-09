from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest
import torch

from mi.data.interpbench_model_pool import (
    InterpBenchCaseProfile,
    InterpBenchModelPool,
    InterpBenchModelPoolConfig,
    InterpBenchResidencyPolicy,
    InterpBenchTrainingMode,
    collect_interpbench_case_profiles,
    list_interpbench_case_ids,
    load_interpbench_case_profile,
    recommend_interpbench_training_layout,
    resolve_interpbench_training_case_ids,
    round_robin_interpbench_device_map,
    summarize_interpbench_case_profiles,
)


def test_list_interpbench_case_ids_includes_non_numeric_cases(tmp_path, monkeypatch):
    interpbench_dir = tmp_path / "interpbench"
    additional_dir = tmp_path / "additional"
    for root, case_ids in (
        (interpbench_dir, ("7", "ioi", "ioi_next_token")),
        (additional_dir, ("132",)),
    ):
        for case_id in case_ids:
            case_dir = root / case_id
            case_dir.mkdir(parents=True)
            torch.save({}, case_dir / "ll_model.pth")
            with open(case_dir / "ll_model_cfg.pkl", "wb") as f:
                pickle.dump({}, f)
            with open(case_dir / "edges.pkl", "wb") as f:
                pickle.dump([], f)

    monkeypatch.setattr(
        "mi.data.interpbench.get_interpbench_dir",
        lambda: interpbench_dir,
    )
    monkeypatch.setattr(
        "mi.data.interpbench.get_additional_tracrbench_dir",
        lambda: additional_dir,
    )

    assert list_interpbench_case_ids() == ["7", "ioi", "ioi_next_token", "132"]
    assert list_interpbench_case_ids(include_ioi=False) == ["7", "132"]


def test_resolve_interpbench_training_case_ids_requires_curated_atb(monkeypatch):
    monkeypatch.setattr(
        "mi.data.interpbench_model_pool.summarize_additional_tracrbench_staging",
        lambda: {
            "maintained_missing_artifact_case_ids": ["136"],
            "maintained_missing_case_module_ids": ["136"],
            "maintained_missing_trusted_case_implementation_ids": ["136"],
            "maintained_missing_tracrbench_task_asset_case_ids": ["136"],
            "maintained_validated_artifact_only_case_ids": [],
            "maintained_unvalidated_artifact_only_case_ids": ["136"],
            "maintained_n_ready": 7,
            "maintained_n_expected": 8,
        },
    )

    with pytest.raises(ValueError, match="Maintained stable AdditionalTracrBench staging is incomplete"):
        resolve_interpbench_training_case_ids(
            require_curated_additional_tracrbench=True,
        )


def test_resolve_interpbench_training_case_ids_returns_cases_when_curated_atb_ready(monkeypatch):
    monkeypatch.setattr(
        "mi.data.interpbench_model_pool.summarize_additional_tracrbench_staging",
        lambda: {
            "maintained_missing_artifact_case_ids": [],
            "maintained_missing_case_module_ids": [],
            "maintained_missing_trusted_case_implementation_ids": [],
            "maintained_missing_tracrbench_task_asset_case_ids": [],
            "maintained_validated_artifact_only_case_ids": ["136"],
            "maintained_unvalidated_artifact_only_case_ids": [],
            "maintained_n_ready": 8,
            "maintained_n_expected": 8,
        },
    )
    monkeypatch.setattr(
        "mi.data.interpbench_model_pool.list_interpbench_case_ids",
        lambda *, include_ioi: (
            ["3", "4", "136", "147"] if not include_ioi else ["3", "4", "ioi", "136", "147"]
        ),
    )

    assert resolve_interpbench_training_case_ids(
        require_curated_additional_tracrbench=True,
    ) == ["3", "4", "136"]


def test_load_interpbench_case_profile_reads_checkpoint_and_config(tmp_path, monkeypatch):
    interpbench_dir = tmp_path / "interpbench"
    additional_dir = tmp_path / "additional"
    case_dir = interpbench_dir / "12"
    case_dir.mkdir(parents=True)
    torch.save(
        {
            "w": torch.zeros(3, 4, dtype=torch.float32),
            "b": torch.zeros(5, dtype=torch.float16),
        },
        case_dir / "ll_model.pth",
    )
    with open(case_dir / "ll_model_cfg.pkl", "wb") as f:
        pickle.dump(
            {
                "d_model": 24,
                "n_layers": 3,
                "n_heads": 4,
                "d_head": 6,
                "d_mlp": 96,
                "n_ctx": 10,
                "d_vocab": 13,
            },
            f,
        )
    with open(case_dir / "edges.pkl", "wb") as f:
        pickle.dump([], f)

    monkeypatch.setattr(
        "mi.data.interpbench.get_interpbench_dir",
        lambda: interpbench_dir,
    )
    monkeypatch.setattr(
        "mi.data.interpbench.get_additional_tracrbench_dir",
        lambda: additional_dir,
    )

    profile = load_interpbench_case_profile("12")

    assert profile.case_id == "12"
    assert profile.parameter_count == 17
    assert profile.parameter_bytes == (12 * 4 + 5 * 2)
    assert profile.d_model == 24
    assert profile.n_layers == 3
    assert profile.is_ioi_case is False


def test_collect_and_summarize_interpbench_case_profiles(tmp_path, monkeypatch):
    interpbench_dir = tmp_path / "interpbench"
    additional_dir = tmp_path / "additional"
    for case_id, params in {
        "3": {"x": torch.zeros(2, 2)},
        "ioi": {"y": torch.zeros(4, 4)},
    }.items():
        case_dir = interpbench_dir / case_id
        case_dir.mkdir(parents=True)
        torch.save(params, case_dir / "ll_model.pth")
        with open(case_dir / "ll_model_cfg.pkl", "wb") as f:
            pickle.dump({}, f)
        with open(case_dir / "edges.pkl", "wb") as f:
            pickle.dump([], f)

    monkeypatch.setattr(
        "mi.data.interpbench.get_interpbench_dir",
        lambda: interpbench_dir,
    )
    monkeypatch.setattr(
        "mi.data.interpbench.get_additional_tracrbench_dir",
        lambda: additional_dir,
    )

    profiles = collect_interpbench_case_profiles(include_ioi=False)
    summary = summarize_interpbench_case_profiles(profiles)

    assert [profile.case_id for profile in profiles] == ["3"]
    assert summary.case_count == 1
    assert summary.largest_case_id == "3"


def test_load_interpbench_case_profile_supports_staged_extension_filenames(
    tmp_path,
    monkeypatch,
):
    interpbench_dir = tmp_path / "interpbench"
    additional_dir = tmp_path / "additional"
    case_dir = additional_dir / "132"
    case_dir.mkdir(parents=True)
    torch.save(
        {
            "w": torch.zeros(2, 3, dtype=torch.float32),
            "b": torch.zeros(2, dtype=torch.float16),
        },
        case_dir / "ll_model_510.pth",
    )
    with open(case_dir / "ll_model_cfg_510.pkl", "wb") as f:
        pickle.dump(
            {
                "d_model": 24,
                "n_layers": 3,
                "n_heads": 4,
                "d_head": 6,
                "d_mlp": 96,
                "n_ctx": 10,
                "d_vocab": 13,
            },
            f,
        )
    with open(case_dir / "edges.pkl", "wb") as f:
        pickle.dump([], f)

    monkeypatch.setattr(
        "mi.data.interpbench.get_interpbench_dir",
        lambda: interpbench_dir,
    )
    monkeypatch.setattr(
        "mi.data.interpbench.get_additional_tracrbench_dir",
        lambda: additional_dir,
    )

    profile = load_interpbench_case_profile("132")

    assert profile.case_id == "132"
    assert profile.parameter_count == 8
    assert profile.parameter_bytes == (6 * 4 + 2 * 2)
    assert profile.d_model == 24


def test_recommend_interpbench_training_layout_prefers_feature_bank():
    profiles = [
        InterpBenchCaseProfile(
            case_id="3",
            checkpoint_bytes=100,
            parameter_count=25,
            parameter_bytes=100,
            d_model=8,
            n_layers=2,
            n_heads=2,
            d_head=4,
            d_mlp=16,
            n_ctx=10,
            d_vocab=5,
            is_ioi_case=False,
        ),
        InterpBenchCaseProfile(
            case_id="4",
            checkpoint_bytes=120,
            parameter_count=50,
            parameter_bytes=200,
            d_model=10,
            n_layers=3,
            n_heads=2,
            d_head=5,
            d_mlp=20,
            n_ctx=10,
            d_vocab=5,
            is_ioi_case=False,
        ),
    ]

    recommendation = recommend_interpbench_training_layout(
        profiles,
        available_gpu_bytes=10_000,
    )

    assert recommendation.fits_on_single_gpu_by_weights is True
    assert recommendation.recommended_training_mode is InterpBenchTrainingMode.OFFLINE_FEATURE_BANK
    assert recommendation.recommended_residency_policy is InterpBenchResidencyPolicy.GPU_PRELOAD
    assert "offline feature-bank training" in recommendation.rationale.lower()


def test_round_robin_interpbench_device_map_assigns_evenly():
    mapping = round_robin_interpbench_device_map(
        ["3", "4", "5", "6"],
        ["cuda:0", "cuda:1"],
    )
    assert mapping == {
        "3": "cuda:0",
        "4": "cuda:1",
        "5": "cuda:0",
        "6": "cuda:1",
    }


def test_interpbench_model_pool_loads_lazily():
    calls = []

    def loader(case_id: str, device: str):
        calls.append((case_id, device))
        return SimpleNamespace(case_id=case_id, device=device)

    pool = InterpBenchModelPool(
        ["4", "3"],
        config=InterpBenchModelPoolConfig(
            residency_policy=InterpBenchResidencyPolicy.CPU_LAZY,
            default_device="cpu",
        ),
        loader=loader,
    )

    task = pool.get("3")

    assert task.case_id == "3"
    assert calls == [("3", "cpu")]
    assert pool.loaded_case_ids == ("3",)


def test_interpbench_model_pool_preloads_on_init():
    calls = []

    def loader(case_id: str, device: str):
        calls.append((case_id, device))
        return SimpleNamespace(case_id=case_id, device=device)

    pool = InterpBenchModelPool(
        ["4", "3"],
        config=InterpBenchModelPoolConfig(
            residency_policy=InterpBenchResidencyPolicy.GPU_PRELOAD,
            default_device="cuda:0",
        ),
        loader=loader,
    )

    assert len(pool) == 2
    assert calls == [("3", "cuda:0"), ("4", "cuda:0")]
