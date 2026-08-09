from __future__ import annotations

from mi.data.exact_circuit_classes import CircuitCase, build_exact_circuit_classes
from mi.data.interpbench_program_analysis import (
    ProgramCaseAnalysis,
    StructuralProgramFold,
    StructuralProgramSplitManifest,
)
from scripts.inspect_structural_split import build_structural_split_audit


def make_case(
    case_id: str,
    source: str,
    program_name: str,
    edges: list[tuple[str, str]],
) -> CircuitCase:
    nodes = tuple(sorted({node for edge in edges for node in edge}))
    return CircuitCase(
        case_id=case_id,
        source=source,
        program_name=program_name,
        edges=tuple(sorted(edges)),
        nodes=nodes,
    )


def make_analysis(
    *,
    case_id: str,
    source: str,
    template_hash: str,
    skeleton_hash: str,
    primitive_tags: tuple[str, ...],
    support_hash: str,
    helper_hashes: tuple[str, ...],
    root_operator: str,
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
        helper_hashes=helper_hashes,
        helper_names=helper_hashes,
        main_function_name=root_operator,
        root_path=f"/tmp/case_{case_id}.py",
        root_operator=root_operator,
        is_map_only=False,
    )


def test_build_structural_split_audit_reports_test_overlaps_and_excluded_atb():
    cases = [
        make_case("1", "original", "held out", [("a", "b")]),
        make_case("2", "original", "train peer", [("a", "b")]),
        make_case("3", "original", "other train", [("x", "y")]),
        make_case("4", "new", "excluded atb", [("u", "v")]),
    ]
    analyses = [
        make_analysis(
            case_id="1",
            source="original",
            template_hash="template_a",
            skeleton_hash="held_out_skeleton",
            primitive_tags=("P",),
            support_hash="support_a",
            helper_hashes=("helper_shared",),
            root_operator="op_test",
        ),
        make_analysis(
            case_id="2",
            source="original",
            template_hash="template_a",
            skeleton_hash="train_skeleton",
            primitive_tags=("P",),
            support_hash="support_b",
            helper_hashes=("helper_shared",),
            root_operator="op_train",
        ),
        make_analysis(
            case_id="3",
            source="original",
            template_hash="template_c",
            skeleton_hash="train_skeleton_2",
            primitive_tags=("Q",),
            support_hash="support_c",
            helper_hashes=(),
            root_operator="op_other",
        ),
        make_analysis(
            case_id="4",
            source="new",
            template_hash="template_d",
            skeleton_hash="held_out_skeleton",
            primitive_tags=("P",),
            support_hash="support_d",
            helper_hashes=(),
            root_operator="op_atb",
        ),
    ]
    exact_classes = build_exact_circuit_classes(cases)
    manifest = StructuralProgramSplitManifest(
        benchmark="interpbench",
        version=1,
        n_folds=2,
        trainval_case_ids=("2", "3"),
        test_case_ids=("1",),
        excluded_case_ids=("4",),
        held_out_skeleton_ids=("held_out_skeleton",),
        case_to_template_group={
            "1": "template_a",
            "2": "template_a",
            "3": "template_c",
            "4": "template_d",
        },
        case_to_skeleton_group={
            "1": "held_out_skeleton",
            "2": "train_skeleton",
            "3": "train_skeleton_2",
            "4": "held_out_skeleton",
        },
        case_to_exact_circuit_class={
            "1": "1",
            "2": "1",
            "3": "3",
            "4": "4",
        },
        case_to_leakage_group={
            "1": "1",
            "2": "1",
            "3": "3",
            "4": "4",
        },
        case_to_primitive_seen={
            "1": True,
            "2": True,
            "3": False,
            "4": True,
        },
        folds=(
            StructuralProgramFold(
                fold_index=0,
                train_case_ids=("3",),
                val_case_ids=("2",),
                train_group_ids=("3",),
                val_group_ids=("1",),
                diagnostics={},
            ),
            StructuralProgramFold(
                fold_index=1,
                train_case_ids=("2",),
                val_case_ids=("3",),
                train_group_ids=("1",),
                val_group_ids=("3",),
                diagnostics={},
            ),
        ),
        diagnostics={
            "held_out_family_names": ["family_a"],
            "held_out_selector_case_ids": ["1"],
        },
    )

    audit = build_structural_split_audit(
        cases=cases,
        analyses=analyses,
        exact_classes=exact_classes,
        split_manifest=manifest,
        split_spec={"name": "spec", "version": 1},
    )

    assert audit["summary"]["n_test_cases"] == 1
    assert audit["summary"]["n_trainval_cases"] == 2
    assert audit["summary"]["n_excluded_cases"] == 1
    assert audit["summary"]["n_excluded_atb_cases"] == 1
    assert audit["summary"]["n_test_cases_with_train_exact_class_overlap"] == 1
    assert audit["summary"]["n_test_cases_with_train_leakage_group_overlap"] == 1
    assert audit["summary"]["n_test_cases_with_train_template_overlap"] == 1
    assert audit["summary"]["n_test_cases_with_train_shared_subroutine_overlap"] == 1
    assert audit["summary"]["n_test_cases_with_train_support_shift_overlap"] == 1
    assert audit["excluded_atb_case_ids"] == ["4"]
    assert audit["test_cases"][0]["train_exact_class_case_ids"] == ["2"]
    assert audit["test_cases"][0]["train_same_template_case_ids"] == ["2"]
    assert audit["test_cases"][0]["train_shared_subroutine_case_ids"] == ["2"]
    assert audit["test_cases"][0]["train_support_shift_case_ids"] == ["2"]
