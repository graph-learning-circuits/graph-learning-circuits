from __future__ import annotations

import json

from scripts.line_graph.summarize_additional_tracrbench_validation import main


def test_summarize_additional_tracrbench_validation_writes_summary(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    input_path = tmp_path / "validation.json"
    output_path = tmp_path / "summary.json"
    input_path.write_text(
        json.dumps(
            {
                "n_expected": 3,
                "n_validated": 1,
                "n_failed": 2,
                "validated_case_ids": ["143"],
                "failed_case_ids": ["132", "147"],
                "results": {
                    "132": {
                        "status": "error",
                        "top_candidates": [
                            {"task_name": "make_difference_to_next", "exact_example_accuracy": 0.1},
                            {"task_name": "make_apply_threshold", "exact_example_accuracy": 0.02},
                        ],
                    },
                    "143": {
                        "status": "validated",
                        "task_name": "make_histogram",
                    },
                    "147": {
                        "status": "error",
                        "top_candidates": [
                            {"task_name": "make_difference_to_next", "exact_example_accuracy": 0.2},
                            {"task_name": "make_round", "exact_example_accuracy": 0.15},
                        ],
                    },
                },
            }
        )
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "summarize_additional_tracrbench_validation.py",
            "--input-path",
            str(input_path),
            "--output-path",
            str(output_path),
            "--top-k",
            "5",
        ],
    )

    main()

    payload = json.loads(output_path.read_text())
    stdout_payload = json.loads(capsys.readouterr().out)
    assert payload["n_validated"] == 1
    assert payload["validated_case_ids"] == ["143"]
    assert payload["top_failed_candidates"] == [
        {"task_name": "make_difference_to_next", "count": 2}
    ]
    assert "132" in payload["failed_case_top_candidates"]
    assert stdout_payload == payload
