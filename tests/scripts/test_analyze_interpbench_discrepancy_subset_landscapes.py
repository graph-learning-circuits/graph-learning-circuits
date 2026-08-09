from __future__ import annotations

import json

from mi.data.exact_circuit_classes import CircuitCase
from mi.data.interpbench_circuit_provenance import (
    CaseGroundTruthProvenance,
    build_circuit_snapshot,
)
from mi.evaluation.interpbench_discrepancy_analysis import (
    CaseDiscrepancyAnalysis,
    CaseDiscrepancySubsetLandscape,
    DiscrepancySubsetScore,
)
from scripts.analyze_interpbench_discrepancy_subset_landscapes import main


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
        nodes=("hook_embed", "blocks.0.hook_mlp_out"),
        edges=(("hook_embed", "blocks.0.hook_mlp_out"),),
    )
    rebuilt = build_circuit_snapshot(
        nodes=(
            "hook_embed",
            "blocks.0.attn.hook_result[0]",
            "blocks.0.hook_mlp_out",
        ),
        edges=(
            ("hook_embed", "blocks.0.attn.hook_result[0]"),
            ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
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
        shared_nodes=("blocks.0.hook_mlp_out", "hook_embed"),
        released_only_nodes=(),
        reconstructed_only_nodes=("blocks.0.attn.hook_result[0]",),
        released_only_edges=(),
        reconstructed_only_edges=(
            ("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            ("hook_embed", "blocks.0.attn.hook_result[0]"),
        ),
        reconstruction_error=None,
    )


def test_analyze_interpbench_discrepancy_subset_landscapes_cli_prints_json(
    monkeypatch,
    capsys,
):
    cases = [make_case("21")]
    provenances = [make_provenance("21")]
    analyses = [
        CaseDiscrepancyAnalysis(
            case_id="21",
            source="original",
            program_name="case_21",
            reconstruction_status="benchmark_native_reconstructed",
            terminal_output_status="terminal_output_only_in_reconstruction",
            diagnostic_flags=("node_inventory_differs",),
            ablation_surface_status="ablation_surface_differs",
            released_ablatable_nodes=("blocks.0.hook_mlp_out",),
            reconstructed_ablatable_nodes=("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            shared_ablatable_nodes=("blocks.0.hook_mlp_out",),
            released_only_ablatable_nodes=(),
            reconstructed_only_ablatable_nodes=("blocks.0.attn.hook_result[0]",),
        )
    ]
    landscapes = [
        CaseDiscrepancySubsetLandscape(
            case_id="21",
            source="original",
            program_name="case_21",
            shared_ablatable_nodes=("blocks.0.hook_mlp_out",),
            released_only_ablatable_nodes=(),
            reconstructed_only_ablatable_nodes=("blocks.0.attn.hook_result[0]",),
            subset_scores=(
                DiscrepancySubsetScore(
                    subset_kind="shared_kept_set",
                    added_node_labels=(),
                    kept_node_labels=("blocks.0.hook_mlp_out",),
                    retained_behavior=0.4,
                ),
                DiscrepancySubsetScore(
                    subset_kind="reconstructed_kept_set",
                    added_node_labels=("blocks.0.attn.hook_result[0]",),
                    kept_node_labels=("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
                    retained_behavior=0.75,
                ),
            ),
            max_samples=64,
            batch_size=8,
            use_mean_cache=True,
            relative_change=True,
        )
    ]
    monkeypatch.setattr(
        "scripts.analyze_interpbench_discrepancy_subset_landscapes.load_staged_circuit_cases",
        lambda **_kwargs: cases,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_discrepancy_subset_landscapes.build_case_ground_truth_provenances",
        lambda _cases: provenances,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_discrepancy_subset_landscapes.analyze_case_discrepancies",
        lambda **_kwargs: analyses,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_discrepancy_subset_landscapes.score_case_discrepancy_subset_landscape",
        lambda analysis, **_kwargs: landscapes[0],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_interpbench_discrepancy_subset_landscapes.py",
            "--case-ids",
            "21",
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["selected_case_ids"] == ["21"]
    assert payload["results"][0]["case_id"] == "21"
    assert payload["results"][0]["subset_scores"][1]["subset_kind"] == "reconstructed_kept_set"


def test_analyze_interpbench_discrepancy_subset_landscapes_cli_writes_output_json(
    monkeypatch,
    capsys,
    tmp_path,
):
    cases = [make_case("13")]
    provenances = [make_provenance("13")]
    analyses = [
        CaseDiscrepancyAnalysis(
            case_id="13",
            source="original",
            program_name="case_13",
            reconstruction_status="benchmark_native_reconstructed",
            terminal_output_status="terminal_output_only_in_reconstruction",
            diagnostic_flags=("node_inventory_differs",),
            ablation_surface_status="ablation_surface_differs",
            released_ablatable_nodes=("blocks.0.hook_mlp_out",),
            reconstructed_ablatable_nodes=("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            shared_ablatable_nodes=("blocks.0.hook_mlp_out",),
            released_only_ablatable_nodes=(),
            reconstructed_only_ablatable_nodes=("blocks.0.attn.hook_result[0]",),
        )
    ]
    landscape = CaseDiscrepancySubsetLandscape(
        case_id="13",
        source="original",
        program_name="case_13",
        shared_ablatable_nodes=("blocks.0.hook_mlp_out",),
        released_only_ablatable_nodes=(),
        reconstructed_only_ablatable_nodes=("blocks.0.attn.hook_result[0]",),
        subset_scores=(
            DiscrepancySubsetScore(
                subset_kind="shared_kept_set",
                added_node_labels=(),
                kept_node_labels=("blocks.0.hook_mlp_out",),
                retained_behavior=0.4,
            ),
        ),
        max_samples=64,
        batch_size=8,
        use_mean_cache=True,
        relative_change=True,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_discrepancy_subset_landscapes.load_staged_circuit_cases",
        lambda **_kwargs: cases,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_discrepancy_subset_landscapes.build_case_ground_truth_provenances",
        lambda _cases: provenances,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_discrepancy_subset_landscapes.analyze_case_discrepancies",
        lambda **_kwargs: analyses,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_discrepancy_subset_landscapes.score_case_discrepancy_subset_landscape",
        lambda analysis, **_kwargs: landscape,
    )
    output_path = tmp_path / "subset_landscapes.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_interpbench_discrepancy_subset_landscapes.py",
            "--case-ids",
            "13",
            "--output-json",
            str(output_path),
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["selected_case_ids"] == ["13"]
    assert json.loads(output_path.read_text(encoding="utf-8"))["selected_case_ids"] == ["13"]
