"""Reporting metrics to an external tracker, when one is configured.

Local JSON and checkpoints are written either way and are what results are
read from.
A tracker only mirrors them, so a run is complete whether or not one was
attached.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence
import logging
import os


LOGGER = logging.getLogger(__name__)


class RunTracker(Protocol):
    """What a tracker must implement to receive a run's metrics and artifacts."""

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        *,
        step: int | None = None,
    ) -> None:
        ...

    def log_summary(self, values: Mapping[str, float | int | str]) -> None:
        ...

    def log_artifact(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        artifact_type: str | None = None,
    ) -> None:
        ...

    def run_info(self) -> Mapping[str, str]:
        ...

    def finish(self) -> None:
        ...


class DisabledTracker:
    """No-op tracker used when external tracking is disabled."""

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        *,
        step: int | None = None,
    ) -> None:
        del metrics, step

    def log_summary(self, values: Mapping[str, float | int | str]) -> None:
        del values

    def log_artifact(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        artifact_type: str | None = None,
    ) -> None:
        del path, name, artifact_type

    def run_info(self) -> Mapping[str, str]:
        return {}

    def finish(self) -> None:
        return None


@dataclass(frozen=True)
class WandbConfig:
    """W&B run configuration."""

    project: str = "line-graph-circuit-learning"
    entity: str | None = None
    group: str | None = None
    job_type: str | None = None
    mode: str = "disabled"
    tags: tuple[str, ...] = ()
    name: str | None = None
    init_timeout_seconds: int = 30


class WandbTracker:
    """Mirrors metrics and artifacts to Weights & Biases."""

    def __init__(
        self,
        *,
        config: WandbConfig,
        run_config: Mapping[str, object],
    ) -> None:
        import wandb

        self._wandb = wandb
        self._active = True
        self._run = wandb.init(
            project=config.project,
            entity=config.entity,
            group=config.group,
            job_type=config.job_type,
            mode=config.mode,
            tags=list(config.tags),
            name=config.name,
            config=dict(run_config),
            settings=wandb.Settings(
                quiet=True,
                init_timeout=config.init_timeout_seconds,
            ),
        )
        self._run_info = wandb_run_info_from_run(self._run)

    def _disable(self, exc: Exception, *, stage: str) -> None:
        if not self._active:
            return
        LOGGER.warning(
            "Disabling W&B tracker after %s failure: %s",
            stage,
            exc,
        )
        self._active = False
        try:
            self._wandb.finish()
        except Exception:
            pass
        self._run = None

    def log_metrics(
        self,
        metrics: Mapping[str, float],
        *,
        step: int | None = None,
    ) -> None:
        if not self._active:
            return
        try:
            self._wandb.log(dict(metrics), step=step)
        except Exception as exc:
            self._disable(exc, stage="metric logging")

    def log_summary(self, values: Mapping[str, float | int | str]) -> None:
        if self._run is None or not self._active:
            return
        try:
            for key, value in values.items():
                self._run.summary[key] = value
        except Exception as exc:
            self._disable(exc, stage="summary logging")

    def log_artifact(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        artifact_type: str | None = None,
    ) -> None:
        if not self._active:
            return
        path_obj = Path(path)
        artifact_name = name or path_obj.stem
        try:
            artifact = self._wandb.Artifact(
                artifact_name,
                type=artifact_type or "artifact",
            )
            artifact.add_file(str(path_obj))
            if self._run is not None:
                self._run.log_artifact(artifact)
        except Exception as exc:
            self._disable(exc, stage="artifact logging")

    def run_info(self) -> Mapping[str, str]:
        return dict(self._run_info)

    def finish(self) -> None:
        if not self._active:
            return
        try:
            self._wandb.finish()
        except Exception as exc:
            self._disable(exc, stage="finish")


def parse_wandb_tags(raw_tags: str) -> tuple[str, ...]:
    """Parse comma-separated W&B tags."""
    return tuple(tag.strip() for tag in raw_tags.split(",") if tag.strip())


def wandb_run_info_from_run(run: object) -> dict[str, str]:
    """Extract stable run identifiers from a W&B run-like object."""

    payload: dict[str, str] = {}
    run_id = getattr(run, "id", None)
    run_name = getattr(run, "name", None)
    run_url = getattr(run, "url", None)
    run_path = getattr(run, "path", None)
    project = getattr(run, "project", None)
    entity = getattr(run, "entity", None)
    if run_id:
        payload["wandb_run_id"] = str(run_id)
    if run_name:
        payload["wandb_run_name"] = str(run_name)
    if run_url:
        payload["wandb_url"] = str(run_url)
    if isinstance(run_path, (list, tuple)) and run_path:
        payload["wandb_run_path"] = "/".join(str(part) for part in run_path)
    if project:
        payload["wandb_project"] = str(project)
    if entity:
        payload["wandb_entity"] = str(entity)
    return payload


def build_run_tracker(
    *,
    wandb_config: WandbConfig | None = None,
    run_config: Mapping[str, object] | None = None,
) -> RunTracker:
    """Build a tracker from config.

    Tracking stays disabled unless explicitly requested.
    """

    config = wandb_config or WandbConfig()
    if config.mode.lower() in {"", "disabled", "off", "false", "0"}:
        return DisabledTracker()
    try:
        return WandbTracker(
            config=config,
            run_config=run_config or {},
        )
    except Exception as exc:
        LOGGER.warning(
            "Falling back to DisabledTracker because W&B initialization failed: %s",
            exc,
        )
        return DisabledTracker()


def default_run_provenance() -> dict[str, object]:
    """Return lightweight run provenance from the current process environment."""

    payload: dict[str, object] = {}
    for env_key in (
        "SLURM_JOB_ID",
        "SLURM_JOB_NAME",
        "SLURM_JOB_PARTITION",
        "SLURM_JOB_QOS",
        "SLURMD_NODENAME",
        "HOSTNAME",
        "CUDA_VISIBLE_DEVICES",
    ):
        value = os.getenv(env_key)
        if value:
            payload[env_key.lower()] = value
    return payload


__all__ = [
    "DisabledTracker",
    "RunTracker",
    "WandbConfig",
    "WandbTracker",
    "build_run_tracker",
    "default_run_provenance",
    "parse_wandb_tags",
    "wandb_run_info_from_run",
]
