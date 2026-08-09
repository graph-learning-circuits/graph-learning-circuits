from __future__ import annotations

import pytest
from types import SimpleNamespace
import torch

from mi.data.exact_circuit_classes import CircuitCase
from mi.data.interpbench_circuit_provenance import (
    CaseGroundTruthProvenance,
    build_circuit_snapshot,
)
from mi.evaluation.interpbench_discrepancy_analysis import (
    CaseDiscrepancyAnalysis,
    analyze_case_discrepancies,
    build_ablation_surface_summary,
    build_case_discrepancy_analysis,
    case_hook_discrepancy_followup_from_dict,
    case_hook_discrepancy_subset_landscape_from_dict,
    case_discrepancy_analysis_from_dict,
    case_discrepancy_subset_landscape_from_dict,
    canonicalize_ablatable_node_label,
    canonicalize_supported_hook_node_label,
    default_ablation_surface_difference_case_ids,
    default_original_discrepancy_case_ids,
    extract_supported_hook_node_labels,
    HookDiscrepancyAtomicGroup,
    HookDiscrepancyGroupScore,
    HookDiscrepancySubsetScore,
    score_case_hook_discrepancy_followup,
    score_case_hook_discrepancy_subset_landscape,
    DiscrepancySubsetScore,
    extract_ablatable_node_labels,
    score_case_discrepancy_analysis,
    score_case_discrepancy_subset_landscape,
    summarize_case_discrepancy_analyses,
    summarize_case_hook_discrepancy_followups,
    summarize_case_hook_discrepancy_subset_landscapes,
)
from mi.evaluation import interpbench_discrepancy_analysis as discrepancy_analysis


def make_case(
    case_id: str,
    *,
    source: str = "original",
    program_name: str = "demo",
    edges: tuple[tuple[str, str], ...],
    nodes: tuple[str, ...] | None = None,
) -> CircuitCase:
    resolved_nodes = (
        nodes
        if nodes is not None
        else tuple(sorted({node for edge in edges for node in edge}))
    )
    return CircuitCase(
        case_id=case_id,
        source=source,
        program_name=program_name,
        edges=tuple(sorted(edges)),
        nodes=tuple(sorted(resolved_nodes)),
    )


def make_provenance(
    case_id: str,
    *,
    source: str = "original",
    released_nodes: tuple[str, ...],
    released_edges: tuple[tuple[str, str], ...],
    reconstructed_nodes: tuple[str, ...] | None = None,
    reconstructed_edges: tuple[tuple[str, str], ...] | None = None,
    reconstructed_terminal_node: str | None = None,
    reconstruction_status: str = "benchmark_native_reconstructed",
    terminal_output_status: str = "released_includes_terminal_output",
    diagnostic_flags: tuple[str, ...] = ("released_has_resid_post_node",),
) -> CaseGroundTruthProvenance:
    released = build_circuit_snapshot(nodes=released_nodes, edges=released_edges)
    reconstructed = (
        build_circuit_snapshot(
            nodes=reconstructed_nodes,
            edges=reconstructed_edges,
            terminal_node=reconstructed_terminal_node,
        )
        if reconstructed_nodes is not None and reconstructed_edges is not None
        else None
    )
    released_node_set = set(released.nodes)
    released_edge_set = set(released.edges)
    reconstructed_node_set = set(reconstructed.nodes) if reconstructed is not None else set()
    reconstructed_edge_set = set(reconstructed.edges) if reconstructed is not None else set()
    return CaseGroundTruthProvenance(
        case_id=case_id,
        source=source,
        benchmark_case_origin="vendored_interpbench",
        benchmark_case_reference="circuits_benchmark/benchmark/cases/case_demo.py",
        reconstruction_status=reconstruction_status,
        terminal_output_status=terminal_output_status,
        diagnostic_flags=diagnostic_flags,
        released=released,
        reconstructed=reconstructed,
        shared_nodes=tuple(sorted(released_node_set & reconstructed_node_set)),
        released_only_nodes=tuple(sorted(released_node_set - reconstructed_node_set)),
        reconstructed_only_nodes=tuple(sorted(reconstructed_node_set - released_node_set)),
        released_only_edges=tuple(sorted(released_edge_set - reconstructed_edge_set)),
        reconstructed_only_edges=tuple(sorted(reconstructed_edge_set - released_edge_set)),
        reconstruction_error=None,
    )


def test_extract_ablatable_node_labels_keeps_only_benchmark_ablation_surface():
    snapshot = build_circuit_snapshot(
        nodes=(
            "hook_embed",
            "blocks.0.hook_mlp_in",
            "blocks.0.hook_mlp_out",
            "blocks.0.attn.hook_result[1]",
            "blocks.0.hook_resid_post",
        ),
        edges=(("hook_embed", "blocks.0.hook_mlp_in"),),
    )

    assert canonicalize_ablatable_node_label("hook_embed") is None
    assert canonicalize_ablatable_node_label("blocks.0.hook_mlp_out") == "blocks.0.hook_mlp_out"
    assert canonicalize_ablatable_node_label("blocks.0.attn.hook_result[1]") == "blocks.0.attn.hook_result[1]"
    assert extract_ablatable_node_labels(snapshot) == (
        "blocks.0.attn.hook_result[1]",
        "blocks.0.hook_mlp_out",
    )


def test_extract_supported_hook_node_labels_keeps_supported_hook_surface():
    snapshot = build_circuit_snapshot(
        nodes=(
            "hook_embed",
            "hook_pos_embed",
            "blocks.0.hook_q_input[1]",
            "blocks.0.attn.hook_q[1]",
            "blocks.0.attn.hook_result[1]",
            "blocks.0.hook_mlp_in",
            "blocks.0.hook_mlp_out",
            "blocks.0.hook_resid_post",
            "blocks.0.hook_foo",
        ),
        edges=(("hook_embed", "blocks.0.hook_mlp_in"),),
    )

    assert canonicalize_supported_hook_node_label("hook_embed") == "hook_embed"
    assert canonicalize_supported_hook_node_label("blocks.0.hook_q_input[1]") == "blocks.0.hook_q_input[1]"
    assert canonicalize_supported_hook_node_label("blocks.0.hook_foo") is None
    assert extract_supported_hook_node_labels(snapshot) == (
        "hook_embed",
        "hook_pos_embed",
        "blocks.0.hook_q_input[1]",
        "blocks.0.attn.hook_q[1]",
        "blocks.0.attn.hook_result[1]",
        "blocks.0.hook_mlp_in",
        "blocks.0.hook_mlp_out",
        "blocks.0.hook_resid_post",
    )


def test_make_ablation_hook_accepts_keyword_hook_argument():
    node = SimpleNamespace(
        name="blocks.0.hook_mlp_out",
        index=SimpleNamespace(as_index=(slice(None), slice(None))),
    )
    hook_fn = discrepancy_analysis._make_ablation_hook(
        node=node,
        mean_cache={"blocks.0.hook_mlp_out": torch.ones(1, 2)},
        use_mean_cache=True,
    )

    output = torch.zeros(1, 2)
    result = hook_fn(output, hook=object())

    assert torch.equal(result, torch.ones(1, 2))


def test_build_ablation_surface_summary_detects_non_ablatable_only_difference():
    provenance = make_provenance(
        "3",
        released_nodes=(
            "hook_embed",
            "blocks.0.hook_mlp_out",
        ),
        released_edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
        reconstructed_nodes=(
            "hook_embed",
            "blocks.0.hook_mlp_out",
            "blocks.0.hook_resid_post",
        ),
        reconstructed_edges=(
            ("hook_embed", "blocks.0.hook_mlp_out"),
            ("blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"),
        ),
        reconstructed_terminal_node="blocks.0.hook_resid_post",
        terminal_output_status="terminal_output_only_in_reconstruction",
        diagnostic_flags=(
            "released_without_resid_post_node",
            "reconstructed_has_terminal_node",
            "edge_inventory_differs",
        ),
    )

    summary = build_ablation_surface_summary(provenance)

    assert summary["status"] == "ablation_surface_matches"
    assert summary["released_nodes"] == ["blocks.0.hook_mlp_out"]
    assert summary["reconstructed_nodes"] == ["blocks.0.hook_mlp_out"]
    assert summary["released_only_nodes"] == []
    assert summary["reconstructed_only_nodes"] == []


def test_build_case_discrepancy_analysis_records_ablation_surface_difference():
    case = make_case(
        "4",
        edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
    )
    provenance = make_provenance(
        "4",
        released_nodes=("hook_embed", "blocks.0.hook_mlp_out"),
        released_edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
        reconstructed_nodes=(
            "hook_embed",
            "blocks.0.attn.hook_result[0]",
            "blocks.0.hook_mlp_out",
        ),
        reconstructed_edges=(
            ("hook_embed", "blocks.0.attn.hook_result[0]"),
            ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
        ),
        diagnostic_flags=("node_inventory_differs",),
    )

    analysis = build_case_discrepancy_analysis(case=case, provenance=provenance)

    assert analysis.ablation_surface_status == "ablation_surface_differs"
    assert analysis.released_only_ablatable_nodes == ()
    assert analysis.reconstructed_only_ablatable_nodes == ("blocks.0.attn.hook_result[0]",)


def test_score_case_discrepancy_analysis_attaches_behavior_scores(monkeypatch):
    analysis = build_case_discrepancy_analysis(
        case=make_case("7", edges=(("hook_embed", "blocks.0.hook_mlp_out"),)),
        provenance=make_provenance(
            "7",
            released_nodes=("hook_embed", "blocks.0.hook_mlp_out"),
            released_edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=(
                "hook_embed",
                "blocks.0.attn.hook_result[0]",
                "blocks.0.hook_mlp_out",
            ),
            reconstructed_edges=(
                ("hook_embed", "blocks.0.attn.hook_result[0]"),
                ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            ),
        ),
    )
    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._build_case_scoring_context",
        lambda **_kwargs: SimpleNamespace(
            model_ablatable_nodes=("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
        ),
    )
    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._score_kept_node_labels_from_context",
        lambda **kwargs: (
            0.7
            if tuple(kwargs["kept_node_labels"]) == ("blocks.0.hook_mlp_out",)
            else 0.9
        ),
    )

    scored = score_case_discrepancy_analysis(analysis, max_samples=32, batch_size=8)

    assert scored.model_ablatable_nodes == (
        "blocks.0.attn.hook_result[0]",
        "blocks.0.hook_mlp_out",
    )
    assert scored.released_retained_behavior == 0.7
    assert scored.reconstructed_retained_behavior == 0.9
    assert scored.shared_retained_behavior == 0.7
    assert scored.reconstructed_minus_shared == pytest.approx(0.2)
    assert scored.released_only_node_effects == ()
    assert len(scored.reconstructed_only_node_effects) == 1
    reconstructed_only_effect = scored.reconstructed_only_node_effects[0]
    assert reconstructed_only_effect.node_label == "blocks.0.attn.hook_result[0]"
    assert reconstructed_only_effect.added_to_shared_retained_behavior == pytest.approx(0.9)
    assert reconstructed_only_effect.added_to_shared_delta == pytest.approx(0.2)
    assert reconstructed_only_effect.removed_from_parent_retained_behavior == pytest.approx(0.7)
    assert reconstructed_only_effect.removed_from_parent_delta == pytest.approx(0.2)


def test_score_case_discrepancy_analysis_deduplicates_identical_kept_node_sets(monkeypatch):
    analysis = build_case_discrepancy_analysis(
        case=make_case("8", edges=(("hook_embed", "blocks.0.hook_mlp_out"),)),
        provenance=make_provenance(
            "8",
            released_nodes=("hook_embed", "blocks.0.hook_mlp_out"),
            released_edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=(
                "hook_embed",
                "blocks.0.hook_mlp_out",
                "blocks.0.hook_resid_post",
            ),
            reconstructed_edges=(
                ("hook_embed", "blocks.0.hook_mlp_out"),
                ("blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"),
            ),
            reconstructed_terminal_node="blocks.0.hook_resid_post",
            terminal_output_status="terminal_output_only_in_reconstruction",
            diagnostic_flags=("edge_inventory_differs",),
        ),
    )
    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._build_case_scoring_context",
        lambda **_kwargs: SimpleNamespace(
            model_ablatable_nodes=("blocks.0.hook_mlp_out",),
        ),
    )
    calls: list[tuple[str, ...]] = []

    def fake_score(**kwargs):
        calls.append(tuple(kwargs["kept_node_labels"]))
        return 0.75

    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._score_kept_node_labels_from_context",
        fake_score,
    )

    scored = score_case_discrepancy_analysis(analysis, max_samples=16, batch_size=4)

    assert calls == [("blocks.0.hook_mlp_out",)]
    assert scored.released_retained_behavior == pytest.approx(0.75)
    assert scored.reconstructed_retained_behavior == pytest.approx(0.75)
    assert scored.shared_retained_behavior == pytest.approx(0.75)


def test_score_case_discrepancy_subset_landscape_scores_all_discrepancy_subsets(monkeypatch):
    analysis = build_case_discrepancy_analysis(
        case=make_case("21", edges=(("hook_embed", "blocks.0.hook_mlp_out"),)),
        provenance=make_provenance(
            "21",
            released_nodes=("hook_embed", "blocks.0.hook_mlp_out"),
            released_edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=(
                "hook_embed",
                "blocks.0.attn.hook_result[0]",
                "blocks.0.hook_mlp_out",
                "blocks.1.attn.hook_result[0]",
            ),
            reconstructed_edges=(
                ("hook_embed", "blocks.0.hook_mlp_out"),
                ("blocks.0.hook_mlp_out", "blocks.1.attn.hook_result[0]"),
                ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            ),
        ),
    )
    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._build_case_scoring_context",
        lambda **_kwargs: SimpleNamespace(
            model_ablatable_nodes=(
                "blocks.0.attn.hook_result[0]",
                "blocks.0.hook_mlp_out",
                "blocks.1.attn.hook_result[0]",
            ),
        ),
    )
    score_table = {
        ("blocks.0.hook_mlp_out",): 0.40,
        ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"): 0.75,
        ("blocks.0.hook_mlp_out", "blocks.1.attn.hook_result[0]"): 0.55,
        (
            "blocks.0.attn.hook_result[0]",
            "blocks.0.hook_mlp_out",
            "blocks.1.attn.hook_result[0]",
        ): 0.78,
    }
    calls: list[tuple[str, ...]] = []

    def fake_score(**kwargs):
        kept = tuple(kwargs["kept_node_labels"])
        calls.append(kept)
        return score_table[kept]

    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._score_kept_node_labels_from_context",
        fake_score,
    )

    landscape = score_case_discrepancy_subset_landscape(
        analysis,
        max_samples=64,
        batch_size=8,
    )

    assert calls == [
        ("blocks.0.hook_mlp_out",),
        ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
        ("blocks.0.hook_mlp_out", "blocks.1.attn.hook_result[0]"),
        (
            "blocks.0.attn.hook_result[0]",
            "blocks.0.hook_mlp_out",
            "blocks.1.attn.hook_result[0]",
        ),
    ]
    assert landscape.case_id == "21"
    assert landscape.shared_ablatable_nodes == ("blocks.0.hook_mlp_out",)
    assert landscape.released_only_ablatable_nodes == ()
    assert landscape.reconstructed_only_ablatable_nodes == (
        "blocks.0.attn.hook_result[0]",
        "blocks.1.attn.hook_result[0]",
    )
    assert landscape.subset_scores == (
        DiscrepancySubsetScore(
            subset_kind="shared_kept_set",
            added_node_labels=(),
            kept_node_labels=("blocks.0.hook_mlp_out",),
            retained_behavior=0.40,
        ),
        DiscrepancySubsetScore(
            subset_kind="intermediate_subset",
            added_node_labels=("blocks.0.attn.hook_result[0]",),
            kept_node_labels=("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            retained_behavior=0.75,
        ),
        DiscrepancySubsetScore(
            subset_kind="intermediate_subset",
            added_node_labels=("blocks.1.attn.hook_result[0]",),
            kept_node_labels=("blocks.0.hook_mlp_out", "blocks.1.attn.hook_result[0]"),
            retained_behavior=0.55,
        ),
        DiscrepancySubsetScore(
            subset_kind="reconstructed_kept_set",
            added_node_labels=("blocks.0.attn.hook_result[0]", "blocks.1.attn.hook_result[0]"),
            kept_node_labels=(
                "blocks.0.attn.hook_result[0]",
                "blocks.0.hook_mlp_out",
                "blocks.1.attn.hook_result[0]",
            ),
            retained_behavior=0.78,
        ),
    )


def test_score_case_hook_discrepancy_followup_groups_supported_hook_nodes(monkeypatch):
    case = make_case("13", edges=(("hook_embed", "blocks.0.hook_mlp_out"),))
    provenance = make_provenance(
        "13",
        released_nodes=(
            "hook_embed",
            "hook_pos_embed",
            "blocks.0.hook_q_input[1]",
            "blocks.0.attn.hook_q[1]",
            "blocks.0.attn.hook_result[1]",
            "blocks.1.hook_mlp_in",
            "blocks.1.hook_mlp_out",
            "blocks.1.hook_resid_post",
        ),
        released_edges=(
            ("hook_embed", "blocks.1.hook_mlp_in"),
            ("blocks.1.hook_mlp_in", "blocks.1.hook_mlp_out"),
            ("blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"),
        ),
        reconstructed_nodes=("hook_embed",),
        reconstructed_edges=(),
    )
    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._build_case_scoring_context",
        lambda **_kwargs: SimpleNamespace(
            model=object(),
            model_pair=object(),
            test_set=object(),
            mean_cache=None,
        ),
    )
    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._score_ablated_hook_node_labels_from_context",
        lambda **kwargs: 1.0 - 0.1 * len(tuple(kwargs["ablated_node_labels"])),
    )

    followup = score_case_hook_discrepancy_followup(
        case=case,
        provenance=provenance,
        max_samples=32,
        batch_size=8,
    )

    assert followup.released_only_supported_hook_nodes == (
        "hook_pos_embed",
        "blocks.0.hook_q_input[1]",
        "blocks.0.attn.hook_q[1]",
        "blocks.0.attn.hook_result[1]",
        "blocks.1.hook_mlp_in",
        "blocks.1.hook_mlp_out",
        "blocks.1.hook_resid_post",
    )
    assert followup.reconstructed_only_supported_hook_nodes == ()
    assert [score.group_kind for score in followup.group_scores] == [
        "full_discrepancy_set",
        "head_bundle",
        "layer_scalar_bundle",
        "global_scalar_singleton",
    ]
    assert followup.group_scores[0].drop_from_clean == pytest.approx(0.7)
    assert followup.group_scores[-1].group_label == "released-only hook_pos_embed"


def test_case_hook_discrepancy_followup_from_dict_round_trips():
    payload = {
        "case_id": "18",
        "source": "original",
        "program_name": "case_18",
        "reconstruction_status": "benchmark_native_reconstructed",
        "released_only_supported_hook_nodes": [],
        "reconstructed_only_supported_hook_nodes": ["blocks.0.attn.hook_result[0]"],
        "group_scores": [
            {
                "graph_side": "reconstructed_only",
                "group_kind": "full_discrepancy_set",
                "group_label": "rebuilt-only full discrepancy set",
                "node_labels": ["blocks.0.attn.hook_result[0]"],
                "retained_behavior_after_ablation": 0.75,
                "drop_from_clean": 0.25,
            }
        ],
        "max_samples": 64,
        "batch_size": 8,
        "use_mean_cache": True,
        "relative_change": True,
    }

    followup = case_hook_discrepancy_followup_from_dict(payload)

    assert followup.case_id == "18"
    assert followup.group_scores == (
        HookDiscrepancyGroupScore(
            graph_side="reconstructed_only",
            group_kind="full_discrepancy_set",
            group_label="rebuilt-only full discrepancy set",
            node_labels=("blocks.0.attn.hook_result[0]",),
            retained_behavior_after_ablation=0.75,
            drop_from_clean=0.25,
        ),
    )
    summary = summarize_case_hook_discrepancy_followups([followup])
    assert summary["n_group_scores"] == 1
    assert summary["n_groups_with_material_drop"] == 1


def test_score_case_hook_discrepancy_subset_landscape_scores_atomic_group_subsets(
    monkeypatch,
):
    case = make_case("13", edges=(("hook_embed", "blocks.0.hook_mlp_out"),))
    provenance = make_provenance(
        "13",
        released_nodes=(
            "hook_embed",
            "hook_pos_embed",
        ),
        released_edges=(("hook_embed", "hook_pos_embed"),),
        reconstructed_nodes=(
            "hook_embed",
            "blocks.1.hook_mlp_out",
            "blocks.1.hook_resid_post",
        ),
        reconstructed_edges=(
            ("hook_embed", "blocks.1.hook_mlp_out"),
            ("blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"),
        ),
    )
    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._build_case_scoring_context",
        lambda **_kwargs: SimpleNamespace(
            model=object(),
            model_pair=object(),
            test_set=object(),
            mean_cache=None,
        ),
    )
    score_table = {
        (): 1.0,
        ("hook_pos_embed",): 0.85,
        ("blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"): 0.55,
        ("hook_pos_embed", "blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"): 0.25,
    }
    calls: list[tuple[str, ...]] = []

    def fake_score(**kwargs):
        ablated = tuple(kwargs["ablated_node_labels"])
        calls.append(ablated)
        return score_table[ablated]

    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._score_ablated_hook_node_labels_from_context",
        fake_score,
    )

    landscape = score_case_hook_discrepancy_subset_landscape(
        case=case,
        provenance=provenance,
        max_samples=64,
        batch_size=8,
    )

    assert calls == [
        (),
        ("hook_pos_embed",),
        ("blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"),
        ("hook_pos_embed", "blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"),
    ]
    assert landscape.atomic_groups == (
        HookDiscrepancyAtomicGroup(
            graph_side="released_only",
            group_kind="global_scalar_singleton",
            group_label="released-only hook_pos_embed",
            node_labels=("hook_pos_embed",),
        ),
        HookDiscrepancyAtomicGroup(
            graph_side="reconstructed_only",
            group_kind="layer_scalar_bundle",
            group_label="rebuilt-only layer 1 scalar bundle",
            node_labels=("blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"),
        ),
    )
    assert [score.subset_kind for score in landscape.subset_scores] == [
        "clean_baseline",
        "single_atomic_group",
        "single_atomic_group",
        "cross_side_combination",
    ]
    assert landscape.subset_scores[0].selected_group_labels == ()
    assert landscape.subset_scores[0].ablated_node_labels == ()
    assert landscape.subset_scores[0].retained_behavior_after_ablation == pytest.approx(1.0)
    assert landscape.subset_scores[0].drop_from_clean == pytest.approx(0.0)
    assert landscape.subset_scores[1].selected_group_labels == (
        "rebuilt-only layer 1 scalar bundle",
    )
    assert landscape.subset_scores[1].ablated_node_labels == (
        "blocks.1.hook_mlp_out",
        "blocks.1.hook_resid_post",
    )
    assert landscape.subset_scores[1].retained_behavior_after_ablation == pytest.approx(0.55)
    assert landscape.subset_scores[1].drop_from_clean == pytest.approx(0.45)
    assert landscape.subset_scores[2].selected_group_labels == (
        "released-only hook_pos_embed",
    )
    assert landscape.subset_scores[2].ablated_node_labels == ("hook_pos_embed",)
    assert landscape.subset_scores[2].retained_behavior_after_ablation == pytest.approx(0.85)
    assert landscape.subset_scores[2].drop_from_clean == pytest.approx(0.15)
    assert landscape.subset_scores[3].selected_group_labels == (
        "released-only hook_pos_embed",
        "rebuilt-only layer 1 scalar bundle",
    )
    assert landscape.subset_scores[3].ablated_node_labels == (
        "hook_pos_embed",
        "blocks.1.hook_mlp_out",
        "blocks.1.hook_resid_post",
    )
    assert landscape.subset_scores[3].retained_behavior_after_ablation == pytest.approx(0.25)
    assert landscape.subset_scores[3].drop_from_clean == pytest.approx(0.75)


def test_case_hook_discrepancy_subset_landscape_from_dict_round_trips():
    payload = {
        "case_id": "13",
        "source": "original",
        "program_name": "case_13",
        "reconstruction_status": "benchmark_native_reconstructed",
        "atomic_groups": [
            {
                "graph_side": "released_only",
                "group_kind": "global_scalar_singleton",
                "group_label": "released-only hook_pos_embed",
                "node_labels": ["hook_pos_embed"],
            },
            {
                "graph_side": "reconstructed_only",
                "group_kind": "layer_scalar_bundle",
                "group_label": "rebuilt-only layer 1 scalar bundle",
                "node_labels": ["blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"],
            },
        ],
        "subset_scores": [
            {
                "subset_kind": "cross_side_combination",
                "selected_group_labels": [
                    "released-only hook_pos_embed",
                    "rebuilt-only layer 1 scalar bundle",
                ],
                "ablated_node_labels": [
                    "hook_pos_embed",
                    "blocks.1.hook_mlp_out",
                    "blocks.1.hook_resid_post",
                ],
                "retained_behavior_after_ablation": 0.25,
                "drop_from_clean": 0.75,
            }
        ],
        "max_samples": 64,
        "batch_size": 8,
        "use_mean_cache": True,
        "relative_change": True,
    }

    landscape = case_hook_discrepancy_subset_landscape_from_dict(payload)

    assert landscape.atomic_groups == (
        HookDiscrepancyAtomicGroup(
            graph_side="released_only",
            group_kind="global_scalar_singleton",
            group_label="released-only hook_pos_embed",
            node_labels=("hook_pos_embed",),
        ),
        HookDiscrepancyAtomicGroup(
            graph_side="reconstructed_only",
            group_kind="layer_scalar_bundle",
            group_label="rebuilt-only layer 1 scalar bundle",
            node_labels=("blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"),
        ),
    )
    assert landscape.subset_scores == (
        HookDiscrepancySubsetScore(
            subset_kind="cross_side_combination",
            selected_group_labels=(
                "released-only hook_pos_embed",
                "rebuilt-only layer 1 scalar bundle",
            ),
            ablated_node_labels=(
                "hook_pos_embed",
                "blocks.1.hook_mlp_out",
                "blocks.1.hook_resid_post",
            ),
            retained_behavior_after_ablation=0.25,
            drop_from_clean=0.75,
        ),
    )
    summary = summarize_case_hook_discrepancy_subset_landscapes([landscape])
    assert summary["n_atomic_groups"] == 2
    assert summary["n_subset_scores"] == 1
    assert summary["n_cross_side_subset_scores"] == 1
    assert summary["n_subsets_with_material_drop"] == 1


def test_default_original_discrepancy_case_ids_filters_to_original_material_differences():
    cases = [
        make_case("1", source="original", edges=(("a", "b"),)),
        make_case("2", source="original", edges=(("a", "b"),)),
        make_case("132", source="new", edges=(("a", "b"),)),
    ]
    provenances = [
        make_provenance(
            "1",
            released_nodes=("a", "blocks.0.hook_mlp_out"),
            released_edges=(("a", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=("a", "blocks.0.hook_mlp_out"),
            reconstructed_edges=(("a", "blocks.0.hook_mlp_out"),),
            diagnostic_flags=("released_has_resid_post_node",),
        ),
        make_provenance(
            "2",
            released_nodes=("a", "blocks.0.hook_mlp_out"),
            released_edges=(("a", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=("a", "blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"),
            reconstructed_edges=(
                ("a", "blocks.0.hook_mlp_out"),
                ("blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"),
            ),
            reconstructed_terminal_node="blocks.0.hook_resid_post",
            terminal_output_status="terminal_output_only_in_reconstruction",
            diagnostic_flags=("node_inventory_differs",),
        ),
        make_provenance(
            "132",
            source="new",
            released_nodes=("a", "blocks.0.hook_mlp_out"),
            released_edges=(("a", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=("a", "blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"),
            reconstructed_edges=(
                ("a", "blocks.0.hook_mlp_out"),
                ("blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"),
            ),
            reconstructed_terminal_node="blocks.0.hook_resid_post",
            terminal_output_status="terminal_output_only_in_reconstruction",
            diagnostic_flags=("node_inventory_differs",),
        ),
    ]

    assert default_original_discrepancy_case_ids(cases=cases, provenances=provenances) == ["2"]


def test_default_ablation_surface_difference_case_ids_filters_to_behaviorally_visible_differences():
    cases = [
        make_case("3", source="original", edges=(("a", "blocks.0.hook_mlp_out"),)),
        make_case("4", source="original", edges=(("a", "blocks.0.hook_mlp_out"),)),
        make_case("138", source="new", edges=(("a", "blocks.0.hook_mlp_out"),)),
    ]
    provenances = [
        make_provenance(
            "3",
            released_nodes=("a", "blocks.0.hook_mlp_out"),
            released_edges=(("a", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=("a", "blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"),
            reconstructed_edges=(
                ("a", "blocks.0.hook_mlp_out"),
                ("blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"),
            ),
            reconstructed_terminal_node="blocks.0.hook_resid_post",
            terminal_output_status="terminal_output_only_in_reconstruction",
            diagnostic_flags=("edge_inventory_differs",),
        ),
        make_provenance(
            "4",
            released_nodes=("a", "blocks.0.hook_mlp_out"),
            released_edges=(("a", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=(
                "a",
                "blocks.0.attn.hook_result[0]",
                "blocks.0.hook_mlp_out",
            ),
            reconstructed_edges=(
                ("a", "blocks.0.attn.hook_result[0]"),
                ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            ),
            diagnostic_flags=("node_inventory_differs",),
        ),
        make_provenance(
            "138",
            source="new",
            released_nodes=("a", "blocks.0.hook_mlp_out"),
            released_edges=(("a", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=(
                "a",
                "blocks.0.attn.hook_result[0]",
                "blocks.0.hook_mlp_out",
            ),
            reconstructed_edges=(
                ("a", "blocks.0.attn.hook_result[0]"),
                ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            ),
            diagnostic_flags=("node_inventory_differs",),
        ),
    ]

    assert default_ablation_surface_difference_case_ids(
        cases=cases,
        provenances=provenances,
    ) == ["4"]
    assert default_ablation_surface_difference_case_ids(
        cases=cases,
        provenances=provenances,
        include_atb=True,
    ) == ["4", "138"]


def test_analyze_case_discrepancies_uses_default_selection_and_summary(monkeypatch):
    cases = [
        make_case("3", edges=(("hook_embed", "blocks.0.hook_mlp_out"),)),
        make_case("39", edges=(("hook_embed", "blocks.0.hook_mlp_out"),)),
    ]
    provenances = [
        make_provenance(
            "3",
            released_nodes=("hook_embed", "blocks.0.hook_mlp_out"),
            released_edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=(
                "hook_embed",
                "blocks.0.attn.hook_result[0]",
                "blocks.0.hook_mlp_out",
            ),
            reconstructed_edges=(
                ("hook_embed", "blocks.0.attn.hook_result[0]"),
                ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            ),
            diagnostic_flags=("node_inventory_differs",),
        ),
        make_provenance(
            "39",
            released_nodes=("hook_embed", "blocks.0.hook_mlp_out"),
            released_edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
            reconstructed_nodes=("hook_embed", "blocks.0.hook_mlp_out"),
            reconstructed_edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
            diagnostic_flags=("released_has_resid_post_node",),
        ),
    ]

    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._build_case_scoring_context",
        lambda **_kwargs: SimpleNamespace(
            model_ablatable_nodes=("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
        ),
    )
    monkeypatch.setattr(
        "mi.evaluation.interpbench_discrepancy_analysis._score_kept_node_labels_from_context",
        lambda **kwargs: (
            1.0
            if tuple(kwargs["kept_node_labels"])
            == ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out")
            else 0.8
        ),
    )

    analyses = analyze_case_discrepancies(
        cases=cases,
        provenances=provenances,
        score_behavior=True,
    )
    summary = summarize_case_discrepancy_analyses(analyses)

    assert [analysis.case_id for analysis in analyses] == ["3"]
    assert summary["n_cases"] == 1
    assert summary["n_ablation_surface_differences"] == 1
    assert summary["n_scored_cases"] == 1


def test_summarize_case_discrepancy_analyses_uses_tolerance_for_behavior_comparisons():
    analyses = [
        CaseDiscrepancyAnalysis(
            case_id="20",
            source="original",
            program_name="spam-detector",
            reconstruction_status="benchmark_native_reconstructed",
            terminal_output_status="terminal_output_only_in_reconstruction",
            diagnostic_flags=("node_inventory_differs",),
            ablation_surface_status="ablation_surface_differs",
            released_ablatable_nodes=("blocks.0.attn.hook_result[0]",),
            reconstructed_ablatable_nodes=("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            shared_ablatable_nodes=("blocks.0.attn.hook_result[0]",),
            released_only_ablatable_nodes=(),
            reconstructed_only_ablatable_nodes=("blocks.0.hook_mlp_out",),
            released_retained_behavior=0.7712855641039026,
            reconstructed_retained_behavior=0.7713037559051474,
            shared_retained_behavior=0.7712855641039026,
            reconstructed_only_node_effects=(
                discrepancy_analysis.NodeInterventionEffect(
                    node_label="blocks.0.hook_mlp_out",
                    added_to_shared_retained_behavior=0.7713037559051474,
                    added_to_shared_delta=1.8191801244851548e-05,
                    removed_from_parent_retained_behavior=0.7712855641039026,
                    removed_from_parent_delta=1.8191801244851548e-05,
                ),
            ),
        )
    ]

    summary = summarize_case_discrepancy_analyses(analyses)

    assert summary["comparison_tolerance"] == pytest.approx(1e-3)
    assert summary["n_rebuilt_outperforms_released"] == 0
    assert summary["n_released_outperforms_rebuilt"] == 0
    assert summary["n_scored_released_only_nodes"] == 0
    assert summary["n_scored_reconstructed_only_nodes"] == 1
    assert summary["n_reconstructed_only_nodes_help_shared"] == 0
    assert summary["n_reconstructed_only_nodes_needed_within_parent"] == 0


def test_case_discrepancy_analysis_from_dict_round_trips_node_effects():
    payload = {
        "case_id": "21",
        "source": "original",
        "program_name": "make_count_less_freq",
        "reconstruction_status": "benchmark_native_reconstructed",
        "terminal_output_status": "terminal_output_only_in_reconstruction",
        "diagnostic_flags": ["released_without_resid_post_node"],
        "ablation_surface_status": "ablation_surface_differs",
        "released_ablatable_nodes": ["blocks.0.hook_mlp_out"],
        "reconstructed_ablatable_nodes": [
            "blocks.0.attn.hook_result[0]",
            "blocks.0.hook_mlp_out",
        ],
        "shared_ablatable_nodes": ["blocks.0.hook_mlp_out"],
        "released_only_ablatable_nodes": [],
        "reconstructed_only_ablatable_nodes": ["blocks.0.attn.hook_result[0]"],
        "model_ablatable_nodes": [
            "blocks.0.attn.hook_result[0]",
            "blocks.0.hook_mlp_out",
        ],
        "released_retained_behavior": 0.45,
        "reconstructed_retained_behavior": 0.75,
        "shared_retained_behavior": 0.45,
        "released_minus_shared": 0.0,
        "reconstructed_minus_shared": 0.30,
        "max_samples": 64,
        "batch_size": 8,
        "use_mean_cache": True,
        "relative_change": True,
        "released_only_node_effects": [],
        "reconstructed_only_node_effects": [
            {
                "node_label": "blocks.0.attn.hook_result[0]",
                "added_to_shared_retained_behavior": 0.75,
                "added_to_shared_delta": 0.30,
                "removed_from_parent_retained_behavior": 0.45,
                "removed_from_parent_delta": 0.30,
            }
        ],
    }

    analysis = case_discrepancy_analysis_from_dict(payload)

    assert analysis.case_id == "21"
    assert len(analysis.reconstructed_only_node_effects) == 1
    assert analysis.reconstructed_only_node_effects[0].node_label == "blocks.0.attn.hook_result[0]"
    assert analysis.to_dict() == payload


def test_case_discrepancy_subset_landscape_from_dict_round_trips_subset_scores():
    payload = {
        "case_id": "13",
        "source": "original",
        "program_name": "make_count_less_freq",
        "shared_ablatable_nodes": ["blocks.0.hook_mlp_out"],
        "released_only_ablatable_nodes": [
            "blocks.0.attn.hook_result[1]",
            "blocks.1.hook_mlp_out",
        ],
        "reconstructed_only_ablatable_nodes": [],
        "subset_scores": [
            {
                "subset_kind": "shared_kept_set",
                "added_node_labels": [],
                "kept_node_labels": ["blocks.0.hook_mlp_out"],
                "retained_behavior": 0.4715,
            },
            {
                "subset_kind": "released_kept_set",
                "added_node_labels": [
                    "blocks.0.attn.hook_result[1]",
                    "blocks.1.hook_mlp_out",
                ],
                "kept_node_labels": [
                    "blocks.0.attn.hook_result[1]",
                    "blocks.0.hook_mlp_out",
                    "blocks.1.hook_mlp_out",
                ],
                "retained_behavior": 1.0,
            },
        ],
        "max_samples": 1000,
        "batch_size": 512,
        "use_mean_cache": True,
        "relative_change": True,
    }

    landscape = case_discrepancy_subset_landscape_from_dict(payload)

    assert landscape.case_id == "13"
    assert landscape.subset_scores[1].subset_kind == "released_kept_set"
    assert landscape.to_dict() == payload
