from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from mi.data.feature_bank import FeatureBankLayout
from mi.data.interpbench_case_selection import (
    default_staged_maintained_case_bank_and_structural_split,
    resolve_maintained_interpbench_case_ids,
)
from mi.data.interpbench_program_analysis import load_structural_program_split_record


def _maintained_layout(tmp_path: Path) -> FeatureBankLayout:
    data_root = Path(tmp_path) / "data"
    (data_root / "interpbench").mkdir(parents=True)
    return FeatureBankLayout(data_root / "cache" / "raw_feature_bank_demo")


def test_submitted_split_b_case_inventory():
    record = load_structural_program_split_record()
    assert len(record.trainval_case_ids) == 25
    assert len(record.test_case_ids) == 16
    assert "ioi" not in record.test_case_ids


def test_staged_case_bank_reads_the_single_complete_record(
    tmp_path,
    monkeypatch,
) -> None:
    calls = {"count": 0}

    def fake_split():
        calls["count"] += 1
        return SimpleNamespace(
            trainval_case_ids=("3", "7"),
            test_case_ids=("67",),
        )

    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.get_data_dir",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection._ordered_maintained_case_ids",
        lambda **_kwargs: ["3", "7", "67"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.load_structural_program_split_record",
        fake_split,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.list_interpbench_case_ids_on_disk",
        lambda **_kwargs: ["3", "7", "67"],
    )

    case_ids, split = default_staged_maintained_case_bank_and_structural_split(
        require_curated_atb=True,
    )

    assert case_ids == ["3", "7", "67"]
    assert split.trainval_case_ids == ("3", "7")
    assert calls["count"] == 1


def test_resolve_maintained_interpbench_case_ids_accepts_valid_atb_train_cases(
    tmp_path,
    monkeypatch,
):
    layout = _maintained_layout(tmp_path)
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.load_structural_program_split_record",
        lambda: SimpleNamespace(
            trainval_case_ids=("3", "132", "173"),
            test_case_ids=("67",),
            excluded_case_ids=("180",),
        ),
    )

    resolved = resolve_maintained_interpbench_case_ids(
        layout,
        raw_case_ids="132,3,132",
        purpose="train",
    )

    assert resolved == ["132", "3"]


def test_resolve_maintained_interpbench_case_ids_default_train_reuses_one_structural_split(
    tmp_path,
    monkeypatch,
):
    layout = _maintained_layout(tmp_path)
    calls = {"count": 0}

    def _fake_structural_split():
        calls["count"] += 1
        return SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67",),
            excluded_case_ids=("180",),
        )

    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.load_structural_program_split_record",
        _fake_structural_split,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["3", "67"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.ADDITIONAL_TRACRBENCH_CASE_IDS",
        ("atb1",),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.list_feature_bank_manifests",
        lambda layout, benchmark="interpbench": [
            SimpleNamespace(case_id="3"),
            SimpleNamespace(case_id="67"),
            SimpleNamespace(case_id="atb1"),
        ],
    )

    resolved = resolve_maintained_interpbench_case_ids(
        layout,
        raw_case_ids="",
        purpose="train",
        require_curated_atb=True,
    )

    assert resolved == ["3", "atb1"]
    assert calls["count"] == 1


def test_resolve_maintained_interpbench_case_ids_default_eval_reuses_one_structural_split(
    tmp_path,
    monkeypatch,
):
    layout = _maintained_layout(tmp_path)
    calls = {"count": 0}

    def _fake_structural_split():
        calls["count"] += 1
        return SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67", "71"),
            excluded_case_ids=("180",),
        )

    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.load_structural_program_split_record",
        _fake_structural_split,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["3", "67", "71"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.ADDITIONAL_TRACRBENCH_CASE_IDS",
        (),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.list_feature_bank_manifests",
        lambda layout, benchmark="interpbench": [
            SimpleNamespace(case_id="3"),
            SimpleNamespace(case_id="67"),
            SimpleNamespace(case_id="71"),
        ],
    )

    resolved = resolve_maintained_interpbench_case_ids(
        layout,
        raw_case_ids="",
        purpose="held_out_eval",
        require_curated_atb=True,
    )

    assert resolved == ["67", "71"]
    assert calls["count"] == 1


def test_resolve_maintained_interpbench_case_ids_default_train_allows_available_subset_when_not_curated(
    tmp_path,
    monkeypatch,
):
    layout = _maintained_layout(tmp_path)
    calls = {"count": 0}

    def _fake_structural_split():
        calls["count"] += 1
        return SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67",),
            excluded_case_ids=(),
        )

    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.load_structural_program_split_record",
        _fake_structural_split,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["3", "67"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.ADDITIONAL_TRACRBENCH_CASE_IDS",
        ("atb1", "atb2"),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.list_feature_bank_manifests",
        lambda layout, benchmark="interpbench": [
            SimpleNamespace(case_id="3"),
            SimpleNamespace(case_id="67"),
            SimpleNamespace(case_id="atb1"),
        ],
    )

    resolved = resolve_maintained_interpbench_case_ids(
        layout,
        raw_case_ids="",
        purpose="train",
        require_curated_atb=False,
    )

    assert resolved == ["3", "atb1"]
    assert calls["count"] == 1


def test_resolve_maintained_interpbench_case_ids_default_train_does_not_require_excluded_atb_cache_entries(
    tmp_path,
    monkeypatch,
):
    layout = _maintained_layout(tmp_path)
    calls = {"count": 0}

    def _fake_structural_split():
        calls["count"] += 1
        return SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67",),
            excluded_case_ids=("atb2",),
        )

    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.load_structural_program_split_record",
        _fake_structural_split,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["3", "67"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.ADDITIONAL_TRACRBENCH_CASE_IDS",
        ("atb1", "atb2"),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_case_selection.list_feature_bank_manifests",
        lambda layout, benchmark="interpbench": [
            SimpleNamespace(case_id="3"),
            SimpleNamespace(case_id="67"),
            SimpleNamespace(case_id="atb1"),
        ],
    )

    resolved = resolve_maintained_interpbench_case_ids(
        layout,
        raw_case_ids="",
        purpose="train",
        require_curated_atb=True,
    )

    assert resolved == ["3", "atb1"]
    assert calls["count"] == 1
