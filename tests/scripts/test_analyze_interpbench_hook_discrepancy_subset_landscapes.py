from __future__ import annotations

import json

from mi.data.exact_circuit_classes import CircuitCase
from mi.data.interpbench_circuit_provenance import (
    CaseGroundTruthProvenance,
    build_circuit_snapshot,
)
from mi.evaluation.interpbench_discrepancy_analysis import (
    CaseHookDiscrepancySubsetLandscape,
    HookDiscrepancyAtomicGroup,
    HookDiscrepancySubsetScore,
)
from scripts.analyze_interpbench_hook_discrepancy_subset_landscapes import main


def make_case(case_id: str, *, source: str = "original") -> CircuitCase:
    return CircuitCase(
        case_id=case_id,
        source=source,
        program_name=f"case_{case_id}",
        edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
        nodes=("blocks.0.hook_mlp_out", "hook_embed"),
    )


def make_provenance(case_id: str, *, source: str = "original") -> CaseGroundTruthProvenance:
    released = build_circuit_snapshot(
        nodes=("hook_embed", "hook_pos_embed"),
        edges=(("hook_embed", "hook_pos_embed"),),
    )
    rebuilt = build_circuit_snapshot(
        nodes=(
            "hook_embed",
            "blocks.1.hook_mlp_out",
            "blocks.1.hook_resid_post",
        ),
        edges=(
            ("hook_embed", "blocks.1.hook_mlp_out"),
            ("blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"),
        ),
    )
    return CaseGroundTruthProvenance(
        case_id=case_id,
        source=source,
        benchmark_case_origin="vendored_interpbench",
        benchmark_case_reference="circuits_benchmark/benchmark/cases/case_demo.py",
        reconstruction_status="benchmark_native_reconstructed",
        terminal_output_status="terminal_output_only_in_reconstruction",
        diagnostic_flags=("node_inventory_differs",),
        released=released,
        reconstructed=rebuilt,
        shared_nodes=("hook_embed",),
        released_only_nodes=("hook_pos_embed",),
        reconstructed_only_nodes=("blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"),
        released_only_edges=(("hook_embed", "hook_pos_embed"),),
        reconstructed_only_edges=(
            ("blocks.1.hook_mlp_out", "blocks.1.hook_resid_post"),
            ("hook_embed", "blocks.1.hook_mlp_out"),
        ),
        reconstruction_error=None,
    )


def make_landscape(case_id: str) -> CaseHookDiscrepancySubsetLandscape:
    return CaseHookDiscrepancySubsetLandscape(
        case_id=case_id,
        source="original",
        program_name=f"case_{case_id}",
        reconstruction_status="benchmark_native_reconstructed",
        atomic_groups=(
            HookDiscrepancyAtomicGroup(
                graph_side="released_only",
                group_kind="global_scalar_singleton",
                group_label="released-only hook_pos_embed",
                node_labels=("hook_pos_embed",),
            ),
        ),
        subset_scores=(
            HookDiscrepancySubsetScore(
                subset_kind="single_atomic_group",
                selected_group_labels=("released-only hook_pos_embed",),
                ablated_node_labels=("hook_pos_embed",),
                retained_behavior_after_ablation=0.85,
                drop_from_clean=0.15,
            ),
        ),
        max_samples=64,
        batch_size=8,
        use_mean_cache=True,
        relative_change=True,
    )


def test_analyze_interpbench_hook_discrepancy_subset_landscapes_cli_prints_json(
    monkeypatch,
    capsys,
):
    cases = [make_case("13")]
    provenances = [make_provenance("13")]
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_subset_landscapes.load_staged_circuit_cases",
        lambda **_kwargs: cases,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_subset_landscapes.build_case_ground_truth_provenances",
        lambda _cases: provenances,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_subset_landscapes.score_case_hook_discrepancy_subset_landscape",
        lambda **_kwargs: make_landscape("13"),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_interpbench_hook_discrepancy_subset_landscapes.py",
            "--case-ids",
            "13",
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["selected_case_ids"] == ["13"]
    assert payload["summary"]["n_atomic_groups"] == 1
    assert payload["results"][0]["subset_scores"][0]["subset_kind"] == "single_atomic_group"


def test_analyze_interpbench_hook_discrepancy_subset_landscapes_cli_writes_output_json(
    monkeypatch,
    capsys,
    tmp_path,
):
    cases = [make_case("18")]
    provenances = [make_provenance("18")]
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_subset_landscapes.load_staged_circuit_cases",
        lambda **_kwargs: cases,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_subset_landscapes.build_case_ground_truth_provenances",
        lambda _cases: provenances,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_subset_landscapes.score_case_hook_discrepancy_subset_landscape",
        lambda **_kwargs: make_landscape("18"),
    )
    output_path = tmp_path / "hook_subset_landscapes.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_interpbench_hook_discrepancy_subset_landscapes.py",
            "--case-ids",
            "18",
            "--output-json",
            str(output_path),
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["selected_case_ids"] == ["18"]
    assert json.loads(output_path.read_text(encoding="utf-8"))["selected_case_ids"] == ["18"]
