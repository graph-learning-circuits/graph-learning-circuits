from __future__ import annotations

import logging
import sys

from mi.utils.run_tracking import (
    DisabledTracker,
    WandbConfig,
    build_run_tracker,
    default_run_provenance,
    parse_wandb_tags,
    wandb_run_info_from_run,
)


def test_parse_wandb_tags_filters_empty_entries():
    assert parse_wandb_tags("a, b ,,c") == ("a", "b", "c")


def test_build_run_tracker_returns_disabled_tracker_when_disabled():
    tracker = build_run_tracker(
        wandb_config=WandbConfig(mode="disabled"),
        run_config={"x": 1},
    )
    assert isinstance(tracker, DisabledTracker)
    assert tracker.run_info() == {}
    tracker.log_metrics({"train/bce": 1.0}, step=1)
    tracker.log_summary({"best_step": 1})
    tracker.finish()


def test_build_run_tracker_exposes_wandb_run_info(monkeypatch):
    class FakeRun:
        id = "abc123"
        name = "demo-run"
        url = "https://wandb.example/run/abc123"
        path = ("example-entity", "line-graph-circuit-learning", "abc123")
        project = "line-graph-circuit-learning"
        entity = "example-entity"
        summary = {}

        def log_artifact(self, artifact):
            del artifact

    class FakeArtifact:
        def __init__(self, name, type):
            del name, type

        def add_file(self, path):
            del path

    class FakeWandb:
        Artifact = FakeArtifact

        @staticmethod
        def Settings(**kwargs):
            return kwargs

        @staticmethod
        def init(**kwargs):
            del kwargs
            return FakeRun()

        @staticmethod
        def log(payload, step=None):
            del payload, step

        @staticmethod
        def finish():
            return None

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb)
    tracker = build_run_tracker(
        wandb_config=WandbConfig(mode="online"),
        run_config={"x": 1},
    )

    assert tracker.run_info() == {
        "wandb_run_id": "abc123",
        "wandb_run_name": "demo-run",
        "wandb_url": "https://wandb.example/run/abc123",
        "wandb_run_path": "example-entity/line-graph-circuit-learning/abc123",
        "wandb_project": "line-graph-circuit-learning",
        "wandb_entity": "example-entity",
    }
    tracker.finish()


def test_build_run_tracker_falls_back_to_disabled_tracker_when_wandb_init_fails(monkeypatch):
    class FakeWandb:
        @staticmethod
        def Settings(**kwargs):
            return kwargs

        @staticmethod
        def init(**kwargs):
            del kwargs
            raise RuntimeError("wandb unavailable")

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb)
    tracker = build_run_tracker(
        wandb_config=WandbConfig(mode="online"),
        run_config={"x": 1},
    )

    assert isinstance(tracker, DisabledTracker)
    assert tracker.run_info() == {}


def test_wandb_tracker_disables_itself_after_runtime_logging_failure(monkeypatch, caplog):
    class FakeRun:
        id = "abc123"
        name = "demo-run"
        url = "https://wandb.example/run/abc123"
        path = ("example-entity", "line-graph-circuit-learning", "abc123")
        project = "line-graph-circuit-learning"
        entity = "example-entity"
        summary = {}

        def log_artifact(self, artifact):
            del artifact

    class FakeArtifact:
        def __init__(self, name, type):
            del name, type

        def add_file(self, path):
            del path

    class FakeWandb:
        Artifact = FakeArtifact
        log_calls = 0

        @staticmethod
        def Settings(**kwargs):
            return kwargs

        @staticmethod
        def init(**kwargs):
            del kwargs
            return FakeRun()

        @staticmethod
        def log(payload, step=None):
            del payload, step
            FakeWandb.log_calls += 1
            raise RuntimeError("logging failed")

        @staticmethod
        def finish():
            return None

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb)
    tracker = build_run_tracker(
        wandb_config=WandbConfig(mode="online"),
        run_config={"x": 1},
    )

    with caplog.at_level(logging.WARNING):
        tracker.log_metrics({"train/bce": 1.0}, step=1)
        tracker.log_metrics({"train/bce": 0.9}, step=2)
        tracker.log_summary({"best_step": 1})
        tracker.finish()

    assert FakeWandb.log_calls == 1
    assert tracker.run_info()["wandb_run_path"] == "example-entity/line-graph-circuit-learning/abc123"
    assert "Disabling W&B tracker after metric logging failure" in caplog.text


def test_default_run_provenance_uses_available_env(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("HOSTNAME", "node-a")
    payload = default_run_provenance()

    assert payload["slurm_job_id"] == "123"
    assert payload["hostname"] == "node-a"


def test_wandb_run_info_from_run_extracts_stable_fields():
    run = type(
        "Run",
        (),
        {
            "id": "abc123",
            "name": "demo-run",
            "url": "https://wandb.example/run/abc123",
            "path": ("example-entity", "line-graph-circuit-learning", "abc123"),
            "project": "line-graph-circuit-learning",
            "entity": "example-entity",
        },
    )()

    assert wandb_run_info_from_run(run) == {
        "wandb_run_id": "abc123",
        "wandb_run_name": "demo-run",
        "wandb_url": "https://wandb.example/run/abc123",
        "wandb_run_path": "example-entity/line-graph-circuit-learning/abc123",
        "wandb_project": "line-graph-circuit-learning",
        "wandb_entity": "example-entity",
    }
