from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from mi.data.feature_bank import FeatureBankLayout
from scripts.line_graph.interpbench_case_selection import (
    DEFAULT_INTERPBENCH_EVAL_CONTRACT,
    InterpBenchEvalContractResolution,
    default_staged_maintained_case_bank_and_structural_split,
    load_interpbench_eval_contract_specs,
    maintained_interpbench_structural_holdout_case_ids,
    resolve_maintained_interpbench_eval_contract,
    resolve_maintained_interpbench_case_ids,
)


def _maintained_layout(tmp_path: Path) -> FeatureBankLayout:
    data_root = Path(tmp_path) / "data"
    (data_root / "interpbench").mkdir(parents=True)
    return FeatureBankLayout(data_root / "cache" / "raw_feature_bank_demo")


def test_default_interpbench_eval_contract_is_paper_16_without_native_ioi() -> None:
    payload = load_interpbench_eval_contract_specs()
    contracts = {
        str(contract["name"]): contract
        for contract in payload["contracts"]
    }

    assert payload["default_contract"] == DEFAULT_INTERPBENCH_EVAL_CONTRACT
    assert DEFAULT_INTERPBENCH_EVAL_CONTRACT == "paper_16"
    assert len(contracts["paper_16"]["case_ids"]) == 16
    assert "ioi" not in contracts["paper_16"]["case_ids"]
    assert "paper_16_plus_ioi" not in contracts


def test_non_default_interpbench_eval_contract_metadata_is_diagnostic() -> None:
    resolution = InterpBenchEvalContractResolution(
        name="paper_structural_family",
        version=1,
        scope="structural_family",
        kind="structural_test_case_ids",
        split_alias="paper_aligned_eval",
        case_ids=("3", "39"),
        benchmark_case_ids=("3", "39"),
        requested_case_ids=("3", "39"),
        structural_holdout_case_ids=("3", "39"),
        availability_dependent=False,
    )

    metadata = resolution.metadata_fields()

    assert not resolution.is_full_benchmark_eval
    assert metadata["benchmark_scope"] == "partial_non_benchmark"
    assert metadata["is_full_benchmark_eval"] is False
    assert metadata["is_partial_non_benchmark"] is True


def test_staged_case_bank_forwards_selected_grouped_fold_count(
    tmp_path,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_split(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            trainval_case_ids=("3", "7"),
            test_case_ids=("67",),
        )

    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.get_data_dir",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection._ordered_maintained_case_ids",
        lambda **_kwargs: ["3", "7", "67"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_staged_structural_program_split_manifest",
        fake_split,
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.list_interpbench_case_ids_on_disk",
        lambda **_kwargs: ["3", "7", "67"],
    )

    case_ids, split = default_staged_maintained_case_bank_and_structural_split(
        require_curated_atb=True,
        split_spec={"version": 1},
        n_folds=5,
    )

    assert case_ids == ["3", "7", "67"]
    assert split.trainval_case_ids == ("3", "7")
    assert captured["n_folds"] == 5


def test_resolve_maintained_interpbench_case_ids_accepts_valid_atb_train_cases(
    tmp_path,
    monkeypatch,
):
    layout = _maintained_layout(tmp_path)
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_staged_structural_program_split_manifest",
        lambda **_kwargs: SimpleNamespace(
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


def test_maintained_interpbench_structural_holdout_case_ids_reads_staged_test_inventory(
    tmp_path,
    monkeypatch,
):
    layout = _maintained_layout(tmp_path)
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_staged_structural_program_split_manifest",
        lambda **_kwargs: SimpleNamespace(
            trainval_case_ids=("3", "132", "173"),
            test_case_ids=("67", "71"),
            excluded_case_ids=("180",),
        ),
    )

    assert maintained_interpbench_structural_holdout_case_ids(layout) == ["67", "71"]


def test_maintained_interpbench_structural_holdout_case_ids_rejects_off_layout_feature_bank_root(
    tmp_path,
) -> None:
    layout = FeatureBankLayout(Path(tmp_path) / "feature_bank")

    with pytest.raises(ValueError, match="requires a feature-bank root under the maintained shared data layout"):
        maintained_interpbench_structural_holdout_case_ids(layout)


def test_explicit_eval_contract_does_not_require_structural_split(
    tmp_path,
    monkeypatch,
) -> None:
    layout = _maintained_layout(tmp_path)
    contracts = {
        str(contract["name"]): contract
        for contract in load_interpbench_eval_contract_specs()["contracts"]
    }
    paper_case_ids = tuple(str(case_id) for case_id in contracts["paper_16"]["case_ids"])
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_staged_structural_program_split_manifest",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("explicit paper_16 contract should not build structural split")
        ),
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.list_feature_bank_manifests",
        lambda layout, benchmark="interpbench": [
            SimpleNamespace(case_id=case_id)
            for case_id in paper_case_ids
        ],
    )

    resolution = resolve_maintained_interpbench_eval_contract(
        layout,
        raw_case_ids="",
        eval_contract="paper_16",
        require_curated_atb=True,
    )

    assert resolution.case_ids == paper_case_ids


def test_explicit_paper_16_metadata_reports_canonical_structural_holdout_ids(
    tmp_path,
    monkeypatch,
) -> None:
    layout = _maintained_layout(tmp_path)
    contracts = {
        str(contract["name"]): contract
        for contract in load_interpbench_eval_contract_specs()["contracts"]
    }
    paper_case_ids = tuple(str(case_id) for case_id in contracts["paper_16"]["case_ids"])
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_staged_structural_program_split_manifest",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("explicit paper_16 contract should not build structural split")
        ),
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.list_feature_bank_manifests",
        lambda layout, benchmark="interpbench": [
            SimpleNamespace(case_id=case_id)
            for case_id in paper_case_ids
        ],
    )

    resolution = resolve_maintained_interpbench_eval_contract(
        layout,
        raw_case_ids="",
        eval_contract="paper_16",
        require_curated_atb=True,
    )

    metadata = resolution.metadata_fields()

    assert metadata["interpbench_eval_contract_name"] == "paper_16"
    assert metadata["interpbench_eval_contract_kind"] == "explicit_case_ids"
    assert metadata["interpbench_structural_holdout_case_ids"] == list(paper_case_ids)
    assert len(metadata["interpbench_structural_holdout_case_ids"]) == 16


def test_resolve_maintained_interpbench_case_ids_default_train_reuses_one_structural_split(
    tmp_path,
    monkeypatch,
):
    layout = _maintained_layout(tmp_path)
    calls = {"count": 0}

    def _fake_structural_split(layout_arg, **_kwargs):
        calls["count"] += 1
        assert layout_arg == layout
        return SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67",),
            excluded_case_ids=("180",),
        )

    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_feature_bank_structural_program_split_manifest",
        _fake_structural_split,
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_staged_structural_program_split_manifest",
        lambda **_kwargs: SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67",),
            excluded_case_ids=("180",),
        ),
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["3", "67"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.validated_additional_tracrbench_case_ids",
        lambda require_validated_cases=True: ["atb1"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.list_feature_bank_manifests",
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

    def _fake_structural_split(layout_arg, **_kwargs):
        calls["count"] += 1
        assert layout_arg == layout
        return SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67", "71"),
            excluded_case_ids=("180",),
        )

    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_feature_bank_structural_program_split_manifest",
        _fake_structural_split,
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_staged_structural_program_split_manifest",
        lambda **_kwargs: SimpleNamespace(
            trainval_case_ids=("3",),
            test_case_ids=("67", "71"),
            excluded_case_ids=("180",),
        ),
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["3", "67", "71"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.validated_additional_tracrbench_case_ids",
        lambda require_validated_cases=True: [],
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.list_feature_bank_manifests",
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
    captured: dict[str, object] = {}

    def _fake_structural_split(layout_arg, **kwargs):
        captured["layout"] = layout_arg
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67",),
            excluded_case_ids=(),
        )

    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_feature_bank_structural_program_split_manifest",
        _fake_structural_split,
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_staged_structural_program_split_manifest",
        lambda **_kwargs: SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67",),
            excluded_case_ids=("atb2",),
        ),
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["3", "67"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.validated_additional_tracrbench_case_ids",
        lambda require_validated_cases=True: ["atb1", "atb2"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.list_feature_bank_manifests",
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
    assert captured["layout"] == layout
    assert captured["kwargs"]["case_ids"] == ["3", "67", "atb1"]
    assert captured["kwargs"]["allow_missing_feature_bank_case_ids"] is True


def test_resolve_maintained_interpbench_case_ids_default_train_does_not_require_excluded_atb_cache_entries(
    tmp_path,
    monkeypatch,
):
    layout = _maintained_layout(tmp_path)
    captured: dict[str, object] = {}

    def _fake_feature_bank_structural_split(layout_arg, **kwargs):
        captured["layout"] = layout_arg
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67",),
            excluded_case_ids=("atb2",),
        )

    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_staged_structural_program_split_manifest",
        lambda **_kwargs: SimpleNamespace(
            trainval_case_ids=("3", "atb1"),
            test_case_ids=("67",),
            excluded_case_ids=("atb2",),
        ),
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.build_feature_bank_structural_program_split_manifest",
        _fake_feature_bank_structural_split,
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["3", "67"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.validated_additional_tracrbench_case_ids",
        lambda require_validated_cases=True: ["atb1", "atb2"],
    )
    monkeypatch.setattr(
        "scripts.line_graph.interpbench_case_selection.list_feature_bank_manifests",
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
    assert captured["layout"] == layout
    assert captured["kwargs"]["case_ids"] == ["3", "67", "atb1"]
    assert captured["kwargs"]["allow_missing_feature_bank_case_ids"] is False
