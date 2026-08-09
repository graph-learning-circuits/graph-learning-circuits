from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from mi.data.exact_circuit_classes import CircuitCase, build_exact_circuit_classes
from mi.data.interpbench_program_analysis import (
    ProgramCaseAnalysis,
    analyze_interpbench_case,
    build_feature_bank_structural_program_split_manifest,
    build_leakage_group_ids,
    build_staged_structural_program_split_manifest,
    build_structural_program_split_manifest,
    default_staged_structural_case_bank_ids,
    default_structural_split_spec_path,
)


def make_case(
    case_id: str,
    edges: list[tuple[str, str]],
    *,
    source: str = "original",
    nodes: tuple[str, ...] | None = None,
) -> CircuitCase:
    resolved_nodes = (
        tuple(sorted({node for edge in edges for node in edge}))
        if nodes is None
        else tuple(nodes)
    )
    return CircuitCase(
        case_id=case_id,
        source=source,
        program_name=f"case {case_id}",
        edges=tuple(sorted(edges)),
        nodes=resolved_nodes,
    )


def make_analysis(
    case_id: str,
    *,
    source: str,
    template_hash: str,
    skeleton_hash: str,
    primitive_tags: tuple[str, ...],
    support_hash: str = "",
) -> ProgramCaseAnalysis:
    return ProgramCaseAnalysis(
        case_id=case_id,
        source=source,
        template_hash=template_hash,
        template_key=template_hash,
        skeleton_hash=skeleton_hash,
        skeleton_key=skeleton_hash,
        primitive_tags=primitive_tags,
        support_hash=support_hash,
        support_key=support_hash,
        helper_hashes=(),
        helper_names=(),
        main_function_name="root",
        root_path=f"/tmp/{case_id}.py",
    )


def test_case_3_and_39_share_template_and_skeleton_but_not_support():
    case_3 = analyze_interpbench_case("3")
    case_39 = analyze_interpbench_case("39")

    assert case_3.template_hash == case_39.template_hash
    assert case_3.skeleton_hash == case_39.skeleton_hash
    assert case_3.support_hash != case_39.support_hash
    assert case_3.primitive_tags


def test_case_97_and_98_share_helper_structure_but_not_full_template():
    case_97 = analyze_interpbench_case("97")
    case_98 = analyze_interpbench_case("98")

    assert case_97.template_hash != case_98.template_hash
    assert set(case_97.helper_hashes) & set(case_98.helper_hashes)


def test_structural_split_holds_out_original_skeleton_and_excludes_matching_atb_cases():
    analyses = [
        make_analysis(
            "1",
            source="original",
            template_hash="tmpl_test",
            skeleton_hash="skel_test",
            primitive_tags=("P_TEST",),
        ),
        make_analysis(
            "2",
            source="original",
            template_hash="tmpl_train_a",
            skeleton_hash="skel_train_a",
            primitive_tags=("P_A",),
        ),
        make_analysis(
            "3",
            source="new",
            template_hash="tmpl_test_atb",
            skeleton_hash="skel_test",
            primitive_tags=("P_TEST",),
        ),
        make_analysis(
            "4",
            source="original",
            template_hash="tmpl_train_b",
            skeleton_hash="skel_train_b",
            primitive_tags=("P_B",),
        ),
        make_analysis(
            "5",
            source="new",
            template_hash="tmpl_train_c",
            skeleton_hash="skel_train_c",
            primitive_tags=("P_C",),
        ),
        make_analysis(
            "6",
            source="new",
            template_hash="tmpl_test",
            skeleton_hash="skel_other",
            primitive_tags=("P_TEST",),
        ),
    ]
    exact_classes = build_exact_circuit_classes(
        [
            make_case("1", [("a", "b")]),
            make_case("2", [("c", "d"), ("d", "e")]),
            make_case("3", [("e", "f")], source="new"),
            make_case("4", [("g", "h"), ("g", "i")]),
            make_case("5", [("i", "j"), ("j", "k"), ("i", "k")], source="new"),
            make_case("6", [("a", "b")], source="new"),
        ]
    )

    manifest = build_structural_program_split_manifest(
        analyses,
        exact_classes=exact_classes,
        held_out_skeleton_ids=["skel_test"],
        n_folds=2,
        min_primitive_support_groups=1,
    )

    assert manifest.test_case_ids == ("1",)
    assert "3" not in manifest.trainval_case_ids
    assert "6" not in manifest.trainval_case_ids
    assert manifest.trainval_case_ids == ("2", "4", "5")
    assert manifest.excluded_case_ids == ("3", "6")
    assert len(manifest.folds) == 2
    assert manifest.case_to_primitive_seen["1"] is False
    assert manifest.case_to_primitive_seen_in_trainval_pool["1"] is False
    assert (
        manifest.to_dict()["case_to_primitive_seen_in_trainval_pool"]["1"]
        is False
    )


def test_structural_split_spec_resolves_family_selectors_to_skeleton_hashes():
    analyses = [
        make_analysis(
            "1",
            source="original",
            template_hash="tmpl_test",
            skeleton_hash="skel_test",
            primitive_tags=("P_TEST",),
            support_hash="support_a",
        ),
        make_analysis(
            "2",
            source="original",
            template_hash="tmpl_train_a",
            skeleton_hash="skel_train_a",
            primitive_tags=("P_A",),
        ),
        make_analysis(
            "3",
            source="new",
            template_hash="tmpl_test_atb",
            skeleton_hash="skel_test",
            primitive_tags=("P_TEST",),
        ),
        make_analysis(
            "4",
            source="original",
            template_hash="tmpl_train_b",
            skeleton_hash="skel_train_b",
            primitive_tags=("P_B",),
        ),
        make_analysis(
            "5",
            source="new",
            template_hash="tmpl_test",
            skeleton_hash="skel_other",
            primitive_tags=("P_TEST",),
        ),
    ]
    exact_classes = build_exact_circuit_classes(
        [
            make_case("1", [("a", "b")]),
            make_case("2", [("c", "d"), ("d", "e")]),
            make_case("3", [("e", "f")], source="new"),
            make_case("4", [("g", "h"), ("g", "i")]),
            make_case("5", [("a", "b")], source="new"),
        ]
    )

    manifest = build_structural_program_split_manifest(
        analyses,
        exact_classes=exact_classes,
        split_spec={
            "name": "demo_structural_split",
            "version": 1,
            "canonicalizer_version": 1,
            "n_folds": 2,
            "min_primitive_support_groups": 1,
            "held_out_families": [
                {
                    "family_name": "demo_family",
                    "representative_case_ids": ["1"],
                }
            ],
        },
    )

    assert manifest.held_out_skeleton_ids == ("skel_test",)
    assert manifest.test_case_ids == ("1",)
    assert manifest.trainval_case_ids == ("2", "4")
    assert manifest.excluded_case_ids == ("3", "5")
    assert manifest.diagnostics["held_out_selector_case_ids"] == ["1"]
    assert manifest.diagnostics["held_out_family_names"] == ["demo_family"]


def test_default_staged_structural_case_bank_ids_drops_excluded_cases_and_keeps_ioi(
    monkeypatch,
):
    analyses = [
        make_analysis(
            "1",
            source="original",
            template_hash="tmpl_test",
            skeleton_hash="skel_test",
            primitive_tags=("P_TEST",),
        ),
        make_analysis(
            "2",
            source="original",
            template_hash="tmpl_train_a",
            skeleton_hash="skel_train_a",
            primitive_tags=("P_A",),
        ),
        make_analysis(
            "3",
            source="new",
            template_hash="tmpl_test_atb",
            skeleton_hash="skel_test",
            primitive_tags=("P_TEST",),
        ),
        make_analysis(
            "4",
            source="new",
            template_hash="tmpl_train_b",
            skeleton_hash="skel_train_b",
            primitive_tags=("P_B",),
        ),
    ]
    staged_cases = [
        make_case("1", [("a", "b")]),
        make_case("2", [("c", "d"), ("d", "e")]),
        make_case("3", [("e", "f")], source="new"),
        make_case("4", [("g", "h"), ("g", "i")], source="new"),
    ]

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.canonical_interpbench_case_ids",
        lambda include_ioi=False: (
            ["1", "interpbench_ioi", "2"]
            if include_ioi
            else ["1", "2"]
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.list_interpbench_case_ids_on_disk",
        lambda **kwargs: (
            ["1", "interpbench_ioi", "2", "3", "4"]
            if kwargs.get("include_ioi")
            else ["1", "2", "3", "4"]
        ),
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.validated_additional_tracrbench_case_ids",
        lambda **_kwargs: ["3", "4"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.load_staged_circuit_cases",
        lambda **_kwargs: staged_cases,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.analyze_interpbench_cases",
        lambda case_ids: [
            analysis for analysis in analyses if analysis.case_id in set(case_ids)
        ],
    )

    split_spec = {
        "name": "demo_structural_split",
        "version": 1,
        "canonicalizer_version": 1,
        "n_folds": 2,
        "min_primitive_support_groups": 1,
        "held_out_families": [
            {
                "family_name": "demo_family",
                "representative_case_ids": ["1"],
            }
        ],
    }

    assert default_staged_structural_case_bank_ids(split_spec=split_spec) == ["1", "2", "4"]
    assert default_staged_structural_case_bank_ids(include_ioi=True, split_spec=split_spec) == [
        "1",
        "interpbench_ioi",
        "2",
        "4",
    ]


def test_default_structural_split_spec_path_uses_stable_filename():
    assert default_structural_split_spec_path().name == "interpbench_structural_split.json"


def test_feature_bank_structural_split_uses_staged_ground_truth_exact_classes(monkeypatch, tmp_path):
    analyses = [
        make_analysis(
            "1",
            source="original",
            template_hash="tmpl_a",
            skeleton_hash="skel_train_a",
            primitive_tags=("P_A",),
        ),
        make_analysis(
            "2",
            source="original",
            template_hash="tmpl_b",
            skeleton_hash="skel_train_b",
            primitive_tags=("P_B",),
        ),
        make_analysis(
            "3",
            source="original",
            template_hash="tmpl_c",
            skeleton_hash="skel_train_c",
            primitive_tags=("P_C",),
        ),
        make_analysis(
            "4",
            source="new",
            template_hash="tmpl_d",
            skeleton_hash="skel_train_d",
            primitive_tags=("P_D",),
        ),
    ]
    staged_cases = [
        make_case("1", [("a", "b")]),
        make_case("2", [("c", "d")]),
        make_case("3", [("a", "b")]),
        make_case("4", [("e", "f")], source="new"),
    ]
    captured: dict[str, object] = {}
    layout = SimpleNamespace(root=tmp_path / "cache" / "raw_feature_bank_demo")
    (tmp_path / "interpbench").mkdir()

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.list_feature_bank_manifests",
        lambda layout, benchmark: [
            SimpleNamespace(case_id="1"),
            SimpleNamespace(case_id="2"),
            SimpleNamespace(case_id="3"),
            SimpleNamespace(case_id="4"),
        ],
    )
    def _load_staged_cases(**kwargs):
        captured["load_kwargs"] = dict(kwargs)
        return [
            case
            for case in staged_cases
            if case.case_id in set(kwargs.get("include_case_ids", ()))
        ]

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.load_staged_circuit_cases",
        _load_staged_cases,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.analyze_interpbench_cases",
        lambda case_ids: [
            analysis for analysis in analyses if analysis.case_id in set(case_ids)
        ],
    )

    def _capture_manifest(analyses_arg, *, exact_classes, **kwargs):
        captured["analysis_case_ids"] = [analysis.case_id for analysis in analyses_arg]
        captured["exact_class_representatives"] = [
            exact_class.representative_case_id for exact_class in exact_classes
        ]
        captured["exact_class_sizes"] = [exact_class.n_members for exact_class in exact_classes]
        captured["kwargs"] = kwargs
        return "ok"

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.build_structural_program_split_manifest",
        _capture_manifest,
    )

    result = build_feature_bank_structural_program_split_manifest(
        layout,
        case_ids=["1", "2", "3", "4"],
    )

    assert result == "ok"
    assert captured["analysis_case_ids"] == ["1", "2", "3", "4"]
    assert captured["exact_class_representatives"] == ["1", "2", "4"]
    assert captured["exact_class_sizes"] == [2, 1, 1]
    assert captured["load_kwargs"]["data_root"] == tmp_path
    assert captured["load_kwargs"]["include_case_ids"] == ["1", "2", "3", "4"]
    assert captured["load_kwargs"]["recover_exact_nodes"] is True
    assert captured["kwargs"]["held_out_skeleton_ids"] is None
    assert captured["kwargs"]["split_spec"]["name"] == "interpbench_paper_main_structural_split"
    assert captured["kwargs"]["n_folds"] is None
    assert captured["kwargs"]["min_primitive_support_groups"] is None
    assert captured["kwargs"]["require_test_cases"] is True


def test_feature_bank_structural_split_fails_closed_on_missing_cached_cases(monkeypatch):
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.list_feature_bank_manifests",
        lambda layout, benchmark: [
            SimpleNamespace(case_id="1"),
            SimpleNamespace(case_id="2"),
        ],
    )

    with pytest.raises(ValueError, match="missing required cached cases: 3"):
        build_feature_bank_structural_program_split_manifest(
            object(),
            case_ids=["1", "2", "3"],
        )


def test_feature_bank_structural_split_requires_staged_ground_truth_edges(monkeypatch):
    layout = SimpleNamespace(root=Path("/tmp/cache/raw_feature_bank_demo"))
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.list_feature_bank_manifests",
        lambda layout, benchmark: [
            SimpleNamespace(case_id="1"),
            SimpleNamespace(case_id="2"),
        ],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.load_staged_circuit_cases",
        lambda **kwargs: [make_case("1", [("a", "b")])],
    )

    with pytest.raises(ValueError, match="edges.pkl artifacts are missing: 2"):
        build_feature_bank_structural_program_split_manifest(
            layout,
            case_ids=["1", "2"],
        )


def test_feature_bank_structural_split_can_recover_missing_cached_case_nodes_without_shrinking_manifest(
    monkeypatch,
):
    layout = SimpleNamespace(root=Path("/tmp/cache/raw_feature_bank_demo"))
    analyses = [
        make_analysis(
            "1",
            source="original",
            template_hash="tmpl_a",
            skeleton_hash="skel_a",
            primitive_tags=("P_A",),
        ),
        make_analysis(
            "2",
            source="new",
            template_hash="tmpl_b",
            skeleton_hash="skel_b",
            primitive_tags=("P_B",),
        ),
    ]
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.list_feature_bank_manifests",
        lambda layout, benchmark: [SimpleNamespace(case_id="1")],
    )

    def _load_staged_cases(**kwargs):
        include_case_ids = tuple(kwargs.get("include_case_ids", ()))
        recover_exact_nodes = bool(kwargs.get("recover_exact_nodes", False))
        captured.setdefault("load_calls", []).append(
            {
                "include_case_ids": include_case_ids,
                "recover_exact_nodes": recover_exact_nodes,
            }
        )
        return [
            make_case(case_id, [(f"{case_id}_src", f"{case_id}_dst")], nodes=(f"{case_id}_n0", f"{case_id}_n1"))
            for case_id in include_case_ids
        ]

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.load_staged_circuit_cases",
        _load_staged_cases,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.analyze_interpbench_cases",
        lambda case_ids: [
            analysis for analysis in analyses if analysis.case_id in set(case_ids)
        ],
    )

    def _capture_manifest(analyses_arg, *, exact_classes, **kwargs):
        captured["analysis_case_ids"] = [analysis.case_id for analysis in analyses_arg]
        captured["exact_class_representatives"] = [
            exact_class.representative_case_id for exact_class in exact_classes
        ]
        return "ok"

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.build_structural_program_split_manifest",
        _capture_manifest,
    )

    result = build_feature_bank_structural_program_split_manifest(
        layout,
        case_ids=["1", "2"],
        allow_missing_feature_bank_case_ids=True,
    )

    assert result == "ok"
    assert captured["analysis_case_ids"] == ["1", "2"]
    assert captured["exact_class_representatives"] == ["1", "2"]
    assert captured["load_calls"] == [
        {
            "include_case_ids": ("1", "2"),
            "recover_exact_nodes": True,
        },
    ]


def test_staged_structural_split_requests_exact_node_recovery(monkeypatch):
    analyses = [
        make_analysis(
            "1",
            source="original",
            template_hash="tmpl_a",
            skeleton_hash="skel_a",
            primitive_tags=("P_A",),
        ),
        make_analysis(
            "2",
            source="original",
            template_hash="tmpl_b",
            skeleton_hash="skel_b",
            primitive_tags=("P_B",),
        ),
    ]
    staged_cases = [
        make_case("1", [("a", "b")]),
        make_case("2", [("c", "d")]),
    ]
    captured: dict[str, object] = {}

    def _load_staged_cases(**kwargs):
        captured["load_kwargs"] = dict(kwargs)
        return staged_cases

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["1", "2"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.validated_additional_tracrbench_case_ids",
        lambda **_kwargs: [],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.load_staged_circuit_cases",
        _load_staged_cases,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.analyze_interpbench_cases",
        lambda case_ids: [
            analysis for analysis in analyses if analysis.case_id in set(case_ids)
        ],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.build_structural_program_split_manifest",
        lambda analyses_arg, *, exact_classes, **kwargs: {
            "analysis_case_ids": [analysis.case_id for analysis in analyses_arg],
            "exact_class_representatives": [
                exact_class.representative_case_id for exact_class in exact_classes
            ],
            "kwargs": kwargs,
        },
    )

    result = build_staged_structural_program_split_manifest()

    assert captured["load_kwargs"]["recover_exact_nodes"] is True
    assert result["analysis_case_ids"] == ["1", "2"]
    assert result["exact_class_representatives"] == ["1", "2"]


def test_staged_structural_split_defaults_to_canonical_original_plus_validated_atb_inventory(
    monkeypatch,
):
    analyses = [
        make_analysis(
            "1",
            source="original",
            template_hash="tmpl_a",
            skeleton_hash="skel_a",
            primitive_tags=("P_A",),
        ),
        make_analysis(
            "2",
            source="original",
            template_hash="tmpl_b",
            skeleton_hash="skel_b",
            primitive_tags=("P_B",),
        ),
        make_analysis(
            "132",
            source="new",
            template_hash="tmpl_c",
            skeleton_hash="skel_c",
            primitive_tags=("P_C",),
        ),
        make_analysis(
            "133",
            source="new",
            template_hash="tmpl_d",
            skeleton_hash="skel_d",
            primitive_tags=("P_D",),
        ),
    ]
    staged_cases = [
        make_case("1", [("a", "b")]),
        make_case("2", [("c", "d")]),
        make_case("132", [("e", "f")], source="new"),
        make_case("133", [("g", "h")], source="new"),
    ]
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["1", "2"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.validated_additional_tracrbench_case_ids",
        lambda **_kwargs: ["132", "133"],
    )

    def _load_staged_cases(**kwargs):
        captured["load_kwargs"] = dict(kwargs)
        return staged_cases

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.load_staged_circuit_cases",
        _load_staged_cases,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.analyze_interpbench_cases",
        lambda case_ids: [
            analysis for analysis in analyses if analysis.case_id in set(case_ids)
        ],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.build_structural_program_split_manifest",
        lambda analyses_arg, *, exact_classes, **kwargs: {
            "analysis_case_ids": [analysis.case_id for analysis in analyses_arg],
            "exact_class_representatives": [
                exact_class.representative_case_id for exact_class in exact_classes
            ],
            "kwargs": kwargs,
        },
    )

    result = build_staged_structural_program_split_manifest()

    assert captured["load_kwargs"]["include_case_ids"] == ["1", "2", "132", "133"]
    assert result["analysis_case_ids"] == ["1", "2", "132", "133"]


def test_staged_structural_split_requires_full_canonical_original_inventory(monkeypatch):
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["1", "2"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.validated_additional_tracrbench_case_ids",
        lambda **_kwargs: [],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.load_staged_circuit_cases",
        lambda **kwargs: [make_case("1", [("a", "b")])],
    )

    with pytest.raises(ValueError, match="required edges.pkl artifacts: 2"):
        build_staged_structural_program_split_manifest()


def test_staged_structural_split_requires_validated_atb_contract(monkeypatch):
    def _raise_missing_contract(**_kwargs):
        raise ValueError(
            "Maintained structural InterpBench+ATB bank resolution requires a validated ATB contract."
        )

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["1", "2"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.validated_additional_tracrbench_case_ids",
        _raise_missing_contract,
    )

    with pytest.raises(ValueError, match="validated ATB contract"):
        build_staged_structural_program_split_manifest()


def test_staged_structural_split_requires_validated_atb_edges_when_contract_includes_them(
    monkeypatch,
):
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["1"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.validated_additional_tracrbench_case_ids",
        lambda **_kwargs: ["132"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.load_staged_circuit_cases",
        lambda **kwargs: [make_case("1", [("a", "b")])],
    )

    with pytest.raises(ValueError, match="required edges.pkl artifacts: 132"):
        build_staged_structural_program_split_manifest()


def test_staged_structural_split_manifest_reuses_cached_result_for_identical_inputs(
    monkeypatch,
):
    analyses = [
        make_analysis(
            "1",
            source="original",
            template_hash="tmpl_a",
            skeleton_hash="skel_a",
            primitive_tags=("P_A",),
        ),
    ]
    staged_cases = [make_case("1", [("a", "b")])]
    calls = {"load": 0, "analyze": 0}

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.canonical_interpbench_case_ids",
        lambda include_ioi=False: ["1"],
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.validated_additional_tracrbench_case_ids",
        lambda **_kwargs: [],
    )

    def _load_staged_cases(**kwargs):
        calls["load"] += 1
        return staged_cases

    def _analyze(case_ids):
        calls["analyze"] += 1
        return [analysis for analysis in analyses if analysis.case_id in set(case_ids)]

    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.load_staged_circuit_cases",
        _load_staged_cases,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.analyze_interpbench_cases",
        _analyze,
    )
    monkeypatch.setattr(
        "mi.data.interpbench_program_analysis.build_structural_program_split_manifest",
        lambda analyses_arg, *, exact_classes, **kwargs: {
            "analysis_case_ids": [analysis.case_id for analysis in analyses_arg],
            "exact_class_representatives": [
                exact_class.representative_case_id for exact_class in exact_classes
            ],
            "kwargs": kwargs,
        },
    )

    first = build_staged_structural_program_split_manifest()
    second = build_staged_structural_program_split_manifest()

    assert first == second
    assert calls["load"] == 1
    assert calls["analyze"] == 1


def test_build_leakage_group_ids_unions_role_preserving_isomorphic_exact_classes():
    analyses = [
        make_analysis(
            "1",
            source="original",
            template_hash="tmpl_a",
            skeleton_hash="skel_a",
            primitive_tags=("P_A",),
        ),
        make_analysis(
            "2",
            source="original",
            template_hash="tmpl_b",
            skeleton_hash="skel_b",
            primitive_tags=("P_B",),
        ),
    ]

    leakage_groups = build_leakage_group_ids(
        analyses,
        case_to_exact_circuit_class={"1": "1", "2": "2"},
        role_preserving_isomorphic_exact_class_pairs=(("1", "2"),),
    )

    assert leakage_groups == {"1": "1", "2": "1"}
