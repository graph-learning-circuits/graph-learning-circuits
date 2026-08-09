from __future__ import annotations

import json
from pathlib import Path

from scripts.analyze_interpbench_feature_graph_audit import main


def test_analyze_interpbench_feature_graph_audit_cli_prints_summary(
    monkeypatch,
    capsys,
    tmp_path: Path,
) -> None:
    payload = {
        "summary": {
            "n_selected_cases": 2,
            "selected_case_ids": ["3", "132"],
        },
        "contract_reference": {},
        "case_rows": [],
        "node_rows": [],
        "edge_rows": [],
        "group_rows": [],
        "pool_rows": [],
        "pool_group_rows": [],
        "graph_comparison_rows": [],
        "structural_split_spec": {"version": 1},
    }
    output_dir = tmp_path / "audit_output"
    monkeypatch.setattr(
        "scripts.analyze_interpbench_feature_graph_audit.load_structural_split_spec",
        lambda path=None: {"version": 1},
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_feature_graph_audit.build_interpbench_feature_graph_audit",
        lambda **kwargs: payload,
    )
    monkeypatch.setattr(
        "scripts.analyze_interpbench_feature_graph_audit.write_interpbench_feature_graph_audit",
        lambda payload, output_dir=None: output_dir if output_dir is not None else output_dir,
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_interpbench_feature_graph_audit.py",
            "--output-dir",
            str(output_dir),
        ],
    )

    main()

    printed = json.loads(capsys.readouterr().out)
    assert printed["n_selected_cases"] == 2
    assert printed["selected_case_ids"] == ["3", "132"]
    assert printed["output_dir"] == str(output_dir)
