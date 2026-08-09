from __future__ import annotations

import json

from mi.data.exact_circuit_classes import CircuitCase
from mi.data.interpbench_circuit_provenance import (
    CaseGroundTruthProvenance,
    build_circuit_snapshot,
)
from mi.evaluation.interpbench_discrepancy_analysis import (
    CaseHookDiscrepancyFollowup,
    HookDiscrepancyGroupScore,
)
from scripts.analyze_interpbench_hook_discrepancy_followups import main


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


def make_followup(case_id: str) -> CaseHookDiscrepancyFollowup:
    return CaseHookDiscrepancyFollowup(
        case_id=case_id,
        source="original",
        program_name=f"case_{case_id}",
        reconstruction_status="benchmark_native_reconstructed",
        released_only_supported_hook_nodes=(),
        reconstructed_only_supported_hook_nodes=("blocks.0.attn.hook_result[0]",),
        group_scores=(
            HookDiscrepancyGroupScore(
                graph_side="reconstructed_only",
                group_kind="full_discrepancy_set",
                group_label="rebuilt-only full discrepancy set",
                node_labels=("blocks.0.attn.hook_result[0]",),
                retained_behavior_after_ablation=0.75,
                drop_from_clean=0.25,
            ),
        ),
        max_samples=64,
        batch_size=8,
        use_mean_cache=True,
        relative_change=True,
    )


def test_analyze_interpbench_hook_discrepancy_followups_cli_prints_json(
    monkeypatch,
    capsys,
):
    cases = [make_case("13")]
    provenances = [make_provenance("13")]
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_followups.load_staged_circuit_cases",
        lambda **_kwargs: cases,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_followups.build_case_ground_truth_provenances",
        lambda _cases: provenances,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_followups.score_case_hook_discrepancy_followup",
        lambda **_kwargs: make_followup("13"),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_interpbench_hook_discrepancy_followups.py",
            "--case-ids",
            "13",
        ],
    )

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["selected_case_ids"] == ["13"]
    assert payload["results"][0]["group_scores"][0]["group_kind"] == "full_discrepancy_set"


def test_analyze_interpbench_hook_discrepancy_followups_cli_writes_output_json(
    monkeypatch,
    capsys,
    tmp_path,
):
    cases = [make_case("18")]
    provenances = [make_provenance("18")]
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_followups.load_staged_circuit_cases",
        lambda **_kwargs: cases,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_followups.build_case_ground_truth_provenances",
        lambda _cases: provenances,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_hook_discrepancy_followups.score_case_hook_discrepancy_followup",
        lambda **_kwargs: make_followup("18"),
    )
    output_path = tmp_path / "hook_followups.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_interpbench_hook_discrepancy_followups.py",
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
