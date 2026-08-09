from __future__ import annotations

import json

from mi.data.exact_circuit_classes import CircuitCase
from mi.data.interpbench_circuit_provenance import (
    CaseGroundTruthProvenance,
    build_circuit_snapshot,
)
from mi.evaluation.interpbench_discrepancy_analysis import CaseDiscrepancyAnalysis
from scripts.analyze_interpbench_circuit_discrepancies import main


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
            "blocks.0.hook_mlp_out",
            "blocks.0.hook_resid_post",
        ),
        edges=(
            ("hook_embed", "blocks.0.hook_mlp_out"),
            ("blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"),
        ),
        terminal_node="blocks.0.hook_resid_post",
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
        reconstructed_only_nodes=("blocks.0.hook_resid_post",),
        released_only_edges=(),
        reconstructed_only_edges=(("blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"),),
        reconstruction_error=None,
    )


def test_analyze_interpbench_circuit_discrepancies_cli_prints_json(
    monkeypatch,
    capsys,
):
    cases = [make_case("3")]
    provenances = [make_provenance("3")]
    analyses = [
        CaseDiscrepancyAnalysis(
            case_id="3",
            source="original",
            program_name="case_3",
            reconstruction_status="benchmark_native_reconstructed",
            terminal_output_status="terminal_output_only_in_reconstruction",
            diagnostic_flags=("node_inventory_differs",),
            ablation_surface_status="ablation_surface_matches",
            released_ablatable_nodes=("blocks.0.hook_mlp_out",),
            reconstructed_ablatable_nodes=("blocks.0.hook_mlp_out",),
            shared_ablatable_nodes=("blocks.0.hook_mlp_out",),
            released_only_ablatable_nodes=(),
            reconstructed_only_ablatable_nodes=(),
            model_ablatable_nodes=("blocks.0.attn.hook_result[0]", "blocks.0.hook_mlp_out"),
            released_retained_behavior=0.8,
            reconstructed_retained_behavior=0.8,
            shared_retained_behavior=0.8,
            released_minus_shared=0.0,
            reconstructed_minus_shared=0.0,
            max_samples=64,
            batch_size=8,
            use_mean_cache=True,
            relative_change=True,
        )
    ]
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.load_staged_circuit_cases",
        lambda **_kwargs: cases,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.build_case_ground_truth_provenances",
        lambda _cases: provenances,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.default_discrepancy_case_ids",
        lambda **_kwargs: ["3"],
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.analyze_case_discrepancies",
        lambda **_kwargs: analyses,
    )
    monkeypatch.setattr(
        "sys.argv",
        ["analyze_interpbench_circuit_discrepancies.py", "--skip-behavior"],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["selected_case_ids"] == ["3"]
    assert payload["progress"]["n_completed_cases"] == 1
    assert payload["summary"]["n_cases"] == 1
    assert payload["results"][0]["case_id"] == "3"


def test_analyze_interpbench_circuit_discrepancies_cli_can_include_explicit_case_ids(
    monkeypatch,
    capsys,
    tmp_path,
):
    cases = [make_case("3"), make_case("132", source="new")]
    provenances = [make_provenance("3"), make_provenance("132", source="new")]
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.load_staged_circuit_cases",
        lambda **_kwargs: cases,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.build_case_ground_truth_provenances",
        lambda _cases: provenances,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.analyze_case_discrepancies",
        lambda **kwargs: [
            CaseDiscrepancyAnalysis(
                case_id=case_id,
                source=("new" if case_id == "132" else "original"),
                program_name=f"case_{case_id}",
                reconstruction_status="benchmark_native_reconstructed",
                terminal_output_status="terminal_output_only_in_reconstruction",
                diagnostic_flags=("node_inventory_differs",),
                ablation_surface_status="ablation_surface_matches",
                released_ablatable_nodes=("blocks.0.hook_mlp_out",),
                reconstructed_ablatable_nodes=("blocks.0.hook_mlp_out",),
                shared_ablatable_nodes=("blocks.0.hook_mlp_out",),
                released_only_ablatable_nodes=(),
                reconstructed_only_ablatable_nodes=(),
            )
            for case_id in kwargs["case_ids"]
        ],
    )
    output_path = tmp_path / "discrepancies.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_interpbench_circuit_discrepancies.py",
            "--case-ids",
            "3",
            "132",
            "--output-json",
            str(output_path),
            "--skip-behavior",
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["selected_case_ids"] == ["3", "132"]
    assert payload["progress"]["n_completed_cases"] == 2
    assert json.loads(output_path.read_text(encoding="utf-8"))["selected_case_ids"] == ["3", "132"]


def test_analyze_interpbench_circuit_discrepancies_cli_can_select_only_surface_differences(
    monkeypatch,
    capsys,
):
    cases = [make_case("3"), make_case("4")]
    provenances = [make_provenance("3"), make_provenance("4")]
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.load_staged_circuit_cases",
        lambda **_kwargs: cases,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.build_case_ground_truth_provenances",
        lambda _cases: provenances,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.default_ablation_surface_difference_case_ids",
        lambda **_kwargs: ["4"],
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_circuit_discrepancies.analyze_case_discrepancies",
        lambda **kwargs: [
            CaseDiscrepancyAnalysis(
                case_id=case_id,
                source="original",
                program_name=f"case_{case_id}",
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
            for case_id in kwargs["case_ids"]
        ],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_interpbench_circuit_discrepancies.py",
            "--only-surface-differences",
            "--skip-behavior",
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["selected_case_ids"] == ["4"]
    assert payload["progress"]["n_completed_cases"] == 1
