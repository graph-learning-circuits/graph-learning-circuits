import hashlib
import json
import subprocess
import sys

from scripts.summarize_profile_events import render_markdown, summarize_profile_events


def test_summarize_profile_events_tracks_peaks_and_open_stages():
    events = [
        {
            "tag": "outer",
            "phase": "start",
            "profile_id": "1",
            "time_unix": 10.0,
            "rss_gib": 1.0,
            "cuda": {"cuda:0/alloc_gib": 0.5},
        },
        {
            "tag": "inner",
            "phase": "start",
            "profile_id": "2",
            "parent_profile_id": "1",
            "time_unix": 11.0,
            "rss_gib": 2.0,
        },
        {
            "tag": "inner",
            "phase": "sample",
            "profile_id": "2",
            "parent_profile_id": "1",
            "time_unix": 12.0,
            "elapsed_s": 1.0,
            "rss_gib": 3.0,
            "cuda": {"cuda:0/alloc_gib": 0.75, "cuda:0/peak_alloc_gib": 1.25},
        },
        {
            "tag": "later-current-alloc",
            "phase": "mark",
            "profile_id": "3",
            "time_unix": 12.5,
            "rss_gib": 1.0,
            "cuda": {"cuda:0/alloc_gib": 1.0, "cuda:0/peak_alloc_gib": 1.0},
        },
        {
            "tag": "outer",
            "phase": "end",
            "profile_id": "1",
            "time_unix": 13.0,
            "elapsed_s": 3.0,
            "rss_gib": 2.5,
        },
    ]

    summary = summarize_profile_events(events)

    assert summary["event_count"] == 5
    assert summary["duration_s"] == 3.0
    assert summary["max_rss_event"]["tag"] == "inner"
    assert summary["max_cuda_alloc_event"]["tag"] == "later-current-alloc"
    assert summary["max_cuda_alloc_event"]["cuda_alloc_gib"] == 1.0
    assert summary["max_cuda_peak_alloc_event"]["tag"] == "inner"
    assert summary["max_cuda_peak_alloc_event"]["cuda_peak_alloc_gib"] == 1.25
    assert summary["open_stage_count"] == 1
    assert summary["open_stages"][0]["tag"] == "inner"
    tag_summaries = {item["tag"]: item for item in summary["tag_summaries"]}
    assert tag_summaries["outer"]["ends"] == 1
    assert tag_summaries["outer"]["total_end_elapsed_s"] == 3.0
    assert tag_summaries["inner"]["samples"] == 1
    assert tag_summaries["inner"]["max_sample_elapsed_s"] == 1.0
    assert tag_summaries["inner"]["max_cuda_peak_alloc_gib"] == 1.25


def test_render_markdown_includes_top_tags():
    summary = summarize_profile_events(
        [
            {
                "tag": "stage",
                "phase": "end",
                "profile_id": "1",
                "elapsed_s": 2.0,
                "rss_gib": 4.0,
            }
        ]
    )

    markdown = render_markdown(summary, top=5)

    assert "# Profile Summary" in markdown
    assert "## Top Tags By Runtime" in markdown
    assert "`stage`" in markdown
    assert "4.0 GiB" in markdown


def test_summarize_profile_events_treats_exceptions_as_terminal():
    summary = summarize_profile_events(
        [
            {
                "tag": "stage",
                "phase": "start",
                "profile_id": "1",
                "time_unix": 1.0,
            },
            {
                "tag": "stage",
                "phase": "exception",
                "profile_id": "1",
                "time_unix": 2.0,
                "elapsed_s": 1.0,
                "rss_gib": 1.25,
            },
        ]
    )

    assert summary["open_stage_count"] == 0
    tag_summaries = {item["tag"]: item for item in summary["tag_summaries"]}
    assert tag_summaries["stage"]["exceptions"] == 1
    assert tag_summaries["stage"]["total_exception_elapsed_s"] == 1.0
    assert tag_summaries["stage"]["max_exception_elapsed_s"] == 1.0


def test_summarize_profile_events_reports_stage_groups_devices_and_deltas():
    summary = summarize_profile_events(
        [
            {
                "tag": "tabpfn feature-axis alignment item chunk",
                "phase": "end",
                "profile_id": "1",
                "elapsed_s": 2.0,
                "rss_gib": 4.0,
                "cuda": {
                    "cuda:0/alloc_gib": 1.0,
                    "cuda:0/reserved_gib": 1.5,
                    "cuda:0/peak_alloc_gib": 2.0,
                },
                "fields": {
                    "stage_rss_delta_gib": 0.25,
                    "stage_cuda": {
                        "cuda:0": {
                            "alloc_gib_delta": 0.5,
                        }
                    },
                },
            },
            {
                "tag": "dagformer structural context batch backbone encode",
                "phase": "end",
                "profile_id": "2",
                "elapsed_s": 3.0,
                "rss_gib": 5.0,
                "cuda": {
                    "cuda:1/alloc_gib": 0.75,
                    "cuda:1/peak_alloc_gib": 1.25,
                },
            },
            {
                "tag": "dagformer structural prompt streamed support rho",
                "phase": "end",
                "profile_id": "3",
                "elapsed_s": 0.5,
            },
            {
                "tag": "line_graph train loss step=1 case=3",
                "phase": "end",
                "profile_id": "4",
                "elapsed_s": 1.5,
            },
            {
                "tag": "line_graph validate predict case=4",
                "phase": "end",
                "profile_id": "5",
                "elapsed_s": 2.5,
            },
            {
                "tag": "heldout test predict case=8",
                "phase": "end",
                "profile_id": "6",
                "elapsed_s": 3.5,
            },
            {
                "tag": "line_graph_hpo resolve case ids",
                "phase": "end",
                "profile_id": "7",
                "elapsed_s": 1.25,
            },
            {
                "tag": "line_graph_hpo preview_backend",
                "phase": "end",
                "profile_id": "8",
                "elapsed_s": 0.75,
            },
            {
                "tag": "line_graph_hpo fold build_backend",
                "phase": "end",
                "profile_id": "9",
                "elapsed_s": 0.5,
            },
            {
                "tag": "feature-bank load_raw_graph disk",
                "phase": "end",
                "profile_id": "10",
                "elapsed_s": 0.6,
            },
        ]
    )

    groups = {item["stage_group"]: item for item in summary["stage_group_summaries"]}
    assert groups["data_loading"]["total_end_elapsed_s"] == 0.6
    assert groups["data_setup"]["total_end_elapsed_s"] == 1.25
    assert groups["model_setup"]["total_end_elapsed_s"] == 1.25
    assert groups["graph_learning"]["total_end_elapsed_s"] == 3.0
    assert groups["feature_alignment"]["total_end_elapsed_s"] == 2.0
    assert groups["feature_alignment"]["max_stage_rss_delta_gib"] == 0.25
    assert groups["pooling"]["total_end_elapsed_s"] == 0.5
    assert groups["evaluation"]["total_end_elapsed_s"] == 6.0
    phases = {
        item["execution_phase"]: item
        for item in summary["execution_phase_summaries"]
    }
    assert phases["training"]["total_end_elapsed_s"] == 1.5
    assert phases["validation"]["total_end_elapsed_s"] == 2.5
    assert phases["held_out_eval"]["total_end_elapsed_s"] == 3.5
    assert phases["data_setup"]["total_end_elapsed_s"] == 3.1
    devices = {item["device"]: item for item in summary["cuda_device_summaries"]}
    assert devices["cuda:0"]["max_peak_alloc_gib"] == 2.0
    assert devices["cuda:0"]["max_stage_alloc_delta_gib"] == 0.5
    assert devices["cuda:1"]["max_alloc_gib"] == 0.75


def test_summarize_profile_events_inherits_execution_phase_from_parent_stage():
    summary = summarize_profile_events(
        [
            {
                "tag": "line_graph train loss step=1 case=3",
                "phase": "start",
                "profile_id": "train",
            },
            {
                "tag": "tabpfn feature-axis alignment item chunk",
                "phase": "end",
                "profile_id": "inner",
                "parent_profile_id": "train",
                "elapsed_s": 4.0,
                "cuda": {"cuda:0/alloc_gib": 3.0},
            },
            {
                "tag": "line_graph train loss step=1 case=3",
                "phase": "end",
                "profile_id": "train",
                "elapsed_s": 5.0,
            },
        ]
    )

    phases = {
        item["execution_phase"]: item
        for item in summary["execution_phase_summaries"]
    }
    assert phases["training"]["total_end_elapsed_s"] == 9.0
    phase_tags = {
        (item["execution_phase"], item["tag"]): item
        for item in summary["execution_phase_tag_summaries"]
    }
    assert phase_tags[
        ("training", "tabpfn feature-axis alignment item chunk")
    ]["total_end_elapsed_s"] == 4.0
    phase_groups = {
        (item["execution_phase"], item["stage_group"]): item
        for item in summary["execution_phase_stage_group_summaries"]
    }
    assert phase_groups[
        ("training", "feature_alignment")
    ]["total_end_elapsed_s"] == 4.0
    assert summary["max_cuda_alloc_event"]["tag"] == (
        "tabpfn feature-axis alignment item chunk"
    )
    assert summary["max_cuda_alloc_event"]["execution_phase"] == "training"


def test_summarize_profile_events_preserves_compact_plan_fields():
    summary = summarize_profile_events(
        [
            {
                "tag": "line_graph validate predict case=113",
                "phase": "start",
                "profile_id": "validation",
            },
            {
                "tag": "feature_attention component_edge_incidence streamed plan",
                "phase": "mark",
                "profile_id": "plan",
                "parent_profile_id": "validation",
                "time_unix": 2.0,
                "fields": {
                    "stream_context_chunk_size": 23,
                    "feature_attention_context_chunk_size": 2,
                    "graph_context_chunk_size": 23,
                    "structural_edges": 40084,
                    "message_edges": 43124,
                    "ignored_tensor_summary": {"shape": [1000, 1648, 64]},
                },
            },
        ]
    )

    assert summary["plan_summaries"] == [
        {
            "execution_phase": "validation",
            "tag": "feature_attention component_edge_incidence streamed plan",
            "count": 1,
            "first_time_unix": 2.0,
            "last_time_unix": 2.0,
            "fields": {
                "stream_context_chunk_size": 23,
                "feature_attention_context_chunk_size": 2,
                "graph_context_chunk_size": 23,
                "structural_edges": 40084,
                "message_edges": 43124,
            },
        }
    ]


def test_profile_event_summarizer_cli_writes_json_and_markdown(tmp_path):
    profile_path = tmp_path / "profile.jsonl"
    output_path = tmp_path / "summary.json"
    markdown_path = tmp_path / "summary.md"
    profile_path.write_text(
        "\n".join(
            [
                json.dumps({"tag": "stage", "phase": "start", "profile_id": "1"}),
                json.dumps(
                    {
                        "tag": "stage",
                        "phase": "end",
                        "profile_id": "1",
                        "elapsed_s": 1.5,
                        "rss_gib": 2.0,
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "scripts/summarize_profile_events.py",
            str(profile_path),
            "--output",
            str(output_path),
            "--markdown",
            str(markdown_path),
        ],
        check=True,
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["event_count"] == 2
    assert payload["profile_jsonl_path"] == str(profile_path)
    assert payload["profile_jsonl_sha256"] == hashlib.sha256(
        profile_path.read_bytes()
    ).hexdigest()
    assert payload["open_stage_count"] == 0
    assert "`stage`" in markdown_path.read_text(encoding="utf-8")


def test_profile_event_summarizer_cli_skips_truncated_tail_line(tmp_path):
    profile_path = tmp_path / "profile.jsonl"
    output_path = tmp_path / "summary.json"
    profile_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "tag": "line_graph_hpo preview_backend",
                        "phase": "end",
                        "profile_id": "1",
                        "elapsed_s": 1.0,
                    }
                ),
                '{"tag": "truncated"',
            ]
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "scripts/summarize_profile_events.py",
            str(profile_path),
            "--output",
            str(output_path),
        ],
        check=True,
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["event_count"] == 1
    groups = {item["stage_group"]: item for item in payload["stage_group_summaries"]}
    assert groups["model_setup"]["total_end_elapsed_s"] == 1.0


def test_render_markdown_includes_phase_stage_groups():
    summary = summarize_profile_events(
        [
            {
                "tag": "line_graph validate predict case=4",
                "phase": "start",
                "profile_id": "validation",
            },
            {
                "tag": "tabpfn feature-axis alignment item chunk",
                "phase": "end",
                "profile_id": "inner",
                "parent_profile_id": "validation",
                "elapsed_s": 2.0,
                "rss_gib": 3.0,
            },
            {
                "tag": "line_graph validate predict case=4",
                "phase": "end",
                "profile_id": "validation",
                "elapsed_s": 3.0,
            },
        ]
    )

    markdown = render_markdown(summary, top=10)

    assert "## Phase Stage Groups" in markdown
    assert "`validation` | `feature_alignment`" in markdown
