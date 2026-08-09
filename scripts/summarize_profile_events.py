"""Summarize structured MI_PROFILE_JSONL event logs."""

from __future__ import annotations

import argparse
import textwrap
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from mi.file_io import sha256_file


def _read_events(path: Path, *, skip_invalid_lines: bool = True) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                if skip_invalid_lines:
                    continue
                raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
            if isinstance(payload, Mapping):
                events.append(dict(payload))
    return events


def _max_cuda_alloc_gib(event: Mapping[str, Any]) -> float | None:
    return _max_cuda_metric_gib(event, suffix="/alloc_gib")


def _max_cuda_peak_alloc_gib(event: Mapping[str, Any]) -> float | None:
    return _max_cuda_metric_gib(event, suffix="/peak_alloc_gib")


def _max_cuda_metric_gib(event: Mapping[str, Any], *, suffix: str) -> float | None:
    cuda = event.get("cuda")
    if not isinstance(cuda, Mapping):
        return None
    values: list[float] = []
    for key, value in cuda.items():
        if str(key).endswith(suffix) and isinstance(value, int | float):
            values.append(float(value))
    return max(values) if values else None


def _cuda_metrics_by_device(event: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    cuda = event.get("cuda")
    if not isinstance(cuda, Mapping):
        return {}
    by_device: dict[str, dict[str, float]] = defaultdict(dict)
    for key, value in cuda.items():
        if "/" not in str(key) or not isinstance(value, int | float):
            continue
        device, metric = str(key).split("/", 1)
        by_device[device][metric] = float(value)
    return dict(by_device)


def _event_digest(event: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if event is None:
        return None
    cuda_alloc = _max_cuda_alloc_gib(event)
    cuda_peak_alloc = _max_cuda_peak_alloc_gib(event)
    digest: dict[str, Any] = {
        "tag": event.get("tag"),
        "phase": event.get("phase"),
        "execution_phase": event.get("execution_phase"),
        "profile_id": event.get("profile_id"),
        "parent_profile_id": event.get("parent_profile_id"),
        "depth": event.get("depth"),
        "time_unix": event.get("time_unix"),
        "elapsed_s": event.get("elapsed_s"),
        "cpu_s": event.get("cpu_s"),
        "rss_gib": event.get("rss_gib"),
        "max_rss_gib": event.get("max_rss_gib"),
        "cuda_alloc_gib": cuda_alloc,
        "cuda_peak_alloc_gib": cuda_peak_alloc,
        "fields": event.get("fields"),
    }
    return {key: value for key, value in digest.items() if value is not None}


def _compact_plan_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key, value in fields.items():
        if value is None or isinstance(value, str | int | float | bool):
            compact[str(key)] = value
        elif isinstance(value, (list, tuple)) and len(value) <= 16 and all(
            item is None or isinstance(item, str | int | float | bool)
            for item in value
        ):
            compact[str(key)] = list(value)
        elif isinstance(value, Mapping):
            nested = {
                str(nested_key): nested_value
                for nested_key, nested_value in value.items()
                if nested_value is None
                or isinstance(nested_value, str | int | float | bool)
            }
            if nested:
                compact[str(key)] = nested
    return compact


def _empty_tag_summary() -> dict[str, Any]:
    return {
        "events": 0,
        "starts": 0,
        "ends": 0,
        "samples": 0,
        "marks": 0,
        "exceptions": 0,
        "total_end_elapsed_s": 0.0,
        "total_exception_elapsed_s": 0.0,
        "max_end_elapsed_s": None,
        "max_exception_elapsed_s": None,
        "max_sample_elapsed_s": None,
        "max_rss_gib": None,
        "max_cuda_alloc_gib": None,
        "max_cuda_peak_alloc_gib": None,
        "max_stage_rss_delta_gib": None,
        "max_stage_cuda_alloc_delta_gib": None,
    }


def _update_max(container: dict[str, Any], key: str, value: Any) -> None:
    if not isinstance(value, int | float):
        return
    current = container.get(key)
    numeric = float(value)
    if current is None or numeric > float(current):
        container[key] = numeric


def _stage_group_for_tag(tag: str) -> str:
    normalized = tag.lower()
    if (
        "runtime_interpbench" in normalized
        or "support episode" in normalized
        or "feature-bank" in normalized
        or "load_raw_graph" in normalized
        or "load raw graph" in normalized
    ):
        return "data_loading"
    if "preview_backend" in normalized or "build_backend" in normalized:
        return "model_setup"
    if (
        "support_preflight" in normalized
        or "store_selection" in normalized
        or "feature_bank_identity" in normalized
        or "split_manifest" in normalized
        or "resolve case ids" in normalized
    ):
        return "data_setup"
    if (
        "heldout" in normalized
        or "validation" in normalized
        or "line_graph validate" in normalized
    ):
        return "evaluation"
    if (
        "deepsets" in normalized
        or "position rho" in normalized
        or "support rho" in normalized
        or "accumulate support" in normalized
        or "accumulate positions" in normalized
        or "pool graph slice states" in normalized
    ):
        return "pooling"
    if (
        "tabpfn" in normalized
        or "feature-axis alignment" in normalized
        or "operator transport" in normalized
        or "feature_attention" in normalized
    ):
        return "feature_alignment"
    if (
        "dagformer" in normalized
        or "structural context batch" in normalized
        or "typed context batch" in normalized
    ):
        return "graph_learning"
    if "prompt_pool" in normalized:
        return "pooling"
    return "other"


def _execution_phase_for_tag(tag: str) -> str:
    normalized = tag.lower()
    if (
        "line_graph train" in normalized
        or "line_graph_hpo fold train" in normalized
    ):
        return "training"
    if (
        "heldout" in normalized
        or "held-out" in normalized
        or "held_out" in normalized
        or "held out" in normalized
    ):
        return "held_out_eval"
    if (
        "line_graph validate" in normalized
        or "validation" in normalized
    ):
        return "validation"
    if (
        "runtime_interpbench" in normalized
        or "support_preflight" in normalized
        or "store_selection" in normalized
        or "feature_bank_identity" in normalized
        or "feature-bank" in normalized
        or "load_raw_graph" in normalized
        or "load raw graph" in normalized
        or "split_manifest" in normalized
        or "resolve case ids" in normalized
        or "preview_backend" in normalized
        or "build_backend" in normalized
    ):
        return "data_setup"
    return "other"


def _execution_phases_by_event(event_list: list[dict[str, Any]]) -> list[str]:
    explicit_by_profile_id: dict[str, str] = {}
    parent_by_profile_id: dict[str, str] = {}
    for event in event_list:
        profile_id = event.get("profile_id")
        if profile_id is None:
            continue
        resolved_profile_id = str(profile_id)
        explicit_phase = _execution_phase_for_tag(
            str(event.get("tag") or "<missing>")
        )
        if explicit_phase != "other" or resolved_profile_id not in explicit_by_profile_id:
            explicit_by_profile_id[resolved_profile_id] = explicit_phase
        parent_profile_id = event.get("parent_profile_id")
        if parent_profile_id is not None:
            parent_by_profile_id[resolved_profile_id] = str(parent_profile_id)

    resolved_by_profile_id: dict[str, str] = {}

    def _resolve_profile_id(profile_id: str, seen: set[str] | None = None) -> str:
        if profile_id in resolved_by_profile_id:
            return resolved_by_profile_id[profile_id]
        seen = set() if seen is None else set(seen)
        if profile_id in seen:
            return "other"
        seen.add(profile_id)
        explicit = explicit_by_profile_id.get(profile_id, "other")
        if explicit != "other":
            resolved_by_profile_id[profile_id] = explicit
            return explicit
        parent_profile_id = parent_by_profile_id.get(profile_id)
        if parent_profile_id is None:
            resolved_by_profile_id[profile_id] = "other"
            return "other"
        resolved = _resolve_profile_id(parent_profile_id, seen)
        resolved_by_profile_id[profile_id] = resolved
        return resolved

    phases: list[str] = []
    for event in event_list:
        explicit = _execution_phase_for_tag(str(event.get("tag") or "<missing>"))
        if explicit != "other":
            phases.append(explicit)
            continue
        profile_id = event.get("profile_id")
        if profile_id is not None:
            phases.append(_resolve_profile_id(str(profile_id)))
            continue
        parent_profile_id = event.get("parent_profile_id")
        if parent_profile_id is not None:
            phases.append(_resolve_profile_id(str(parent_profile_id)))
            continue
        phases.append("other")
    return phases


def annotate_profile_events_with_execution_phase(
    events: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return events annotated with inherited execution-phase labels."""
    event_list = [dict(event) for event in events]
    execution_phases = _execution_phases_by_event(event_list)
    for event, execution_phase in zip(event_list, execution_phases, strict=True):
        event["execution_phase"] = execution_phase
    return event_list


def _stage_delta_fields(event: Mapping[str, Any]) -> tuple[float | None, float | None]:
    fields = event.get("fields")
    if not isinstance(fields, Mapping):
        return None, None
    rss_delta = fields.get("stage_rss_delta_gib")
    max_cuda_delta: float | None = None
    stage_cuda = fields.get("stage_cuda")
    if isinstance(stage_cuda, Mapping):
        for metrics in stage_cuda.values():
            if not isinstance(metrics, Mapping):
                continue
            value = metrics.get("alloc_gib_delta")
            if isinstance(value, int | float):
                numeric = float(value)
                max_cuda_delta = (
                    numeric
                    if max_cuda_delta is None
                    else max(max_cuda_delta, numeric)
                )
    return (
        float(rss_delta) if isinstance(rss_delta, int | float) else None,
        max_cuda_delta,
    )


def summarize_profile_events(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Return a JSON-serializable summary of profile events."""
    event_list = annotate_profile_events_with_execution_phase(events)
    by_tag: dict[str, dict[str, Any]] = defaultdict(_empty_tag_summary)
    by_stage_group: dict[str, dict[str, Any]] = defaultdict(_empty_tag_summary)
    by_execution_phase: dict[str, dict[str, Any]] = defaultdict(_empty_tag_summary)
    by_execution_phase_tag: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        _empty_tag_summary
    )
    by_execution_phase_stage_group: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        _empty_tag_summary
    )
    by_cuda_device: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "events": 0,
            "max_alloc_gib": None,
            "max_reserved_gib": None,
            "max_peak_alloc_gib": None,
            "max_peak_reserved_gib": None,
            "max_stage_alloc_delta_gib": None,
        }
    )
    starts: dict[str, dict[str, Any]] = {}
    completed_ids: set[str] = set()
    last_by_id: dict[str, dict[str, Any]] = {}
    max_rss_event: dict[str, Any] | None = None
    max_cuda_alloc_event: dict[str, Any] | None = None
    max_cuda_peak_alloc_event: dict[str, Any] | None = None
    first_time: float | None = None
    last_time: float | None = None
    plan_summaries_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    for event in event_list:
        execution_phase = str(event.get("execution_phase") or "other")
        tag = str(event.get("tag") or "<missing>")
        phase = str(event.get("phase") or "<missing>")
        stage_group = _stage_group_for_tag(tag)
        summary = by_tag[tag]
        group_summary = by_stage_group[stage_group]
        phase_summary = by_execution_phase[execution_phase]
        phase_tag_summary = by_execution_phase_tag[(execution_phase, tag)]
        phase_group_summary = by_execution_phase_stage_group[(execution_phase, stage_group)]
        for container in (
            summary,
            group_summary,
            phase_summary,
            phase_tag_summary,
            phase_group_summary,
        ):
            container["events"] += 1
        if phase == "start":
            for container in (
                summary,
                group_summary,
                phase_summary,
                phase_tag_summary,
                phase_group_summary,
            ):
                container["starts"] += 1
            profile_id = event.get("profile_id")
            if profile_id is not None:
                starts[str(profile_id)] = event
        elif phase == "end":
            for container in (
                summary,
                group_summary,
                phase_summary,
                phase_tag_summary,
                phase_group_summary,
            ):
                container["ends"] += 1
            profile_id = event.get("profile_id")
            if profile_id is not None:
                completed_ids.add(str(profile_id))
            elapsed_s = event.get("elapsed_s")
            if isinstance(elapsed_s, int | float):
                for container in (
                    summary,
                    group_summary,
                    phase_summary,
                    phase_tag_summary,
                    phase_group_summary,
                ):
                    container["total_end_elapsed_s"] += float(elapsed_s)
                    _update_max(container, "max_end_elapsed_s", elapsed_s)
        elif phase == "sample":
            for container in (
                summary,
                group_summary,
                phase_summary,
                phase_tag_summary,
                phase_group_summary,
            ):
                container["samples"] += 1
                _update_max(container, "max_sample_elapsed_s", event.get("elapsed_s"))
        elif phase == "mark":
            for container in (
                summary,
                group_summary,
                phase_summary,
                phase_tag_summary,
                phase_group_summary,
            ):
                container["marks"] += 1
        elif phase == "exception":
            for container in (
                summary,
                group_summary,
                phase_summary,
                phase_tag_summary,
                phase_group_summary,
            ):
                container["exceptions"] += 1
            profile_id = event.get("profile_id")
            if profile_id is not None:
                completed_ids.add(str(profile_id))
            elapsed_s = event.get("elapsed_s")
            if isinstance(elapsed_s, int | float):
                for container in (
                    summary,
                    group_summary,
                    phase_summary,
                    phase_tag_summary,
                    phase_group_summary,
                ):
                    container["total_exception_elapsed_s"] += float(elapsed_s)
                    _update_max(container, "max_exception_elapsed_s", elapsed_s)

        for container in (
            summary,
            group_summary,
            phase_summary,
            phase_tag_summary,
            phase_group_summary,
        ):
            _update_max(container, "max_rss_gib", event.get("rss_gib"))
        cuda_alloc = _max_cuda_alloc_gib(event)
        cuda_peak_alloc = _max_cuda_peak_alloc_gib(event)
        for container in (
            summary,
            group_summary,
            phase_summary,
            phase_tag_summary,
            phase_group_summary,
        ):
            _update_max(container, "max_cuda_alloc_gib", cuda_alloc)
            _update_max(container, "max_cuda_peak_alloc_gib", cuda_peak_alloc)
        rss_delta, cuda_delta = _stage_delta_fields(event)
        for container in (
            summary,
            group_summary,
            phase_summary,
            phase_tag_summary,
            phase_group_summary,
        ):
            _update_max(container, "max_stage_rss_delta_gib", rss_delta)
            _update_max(container, "max_stage_cuda_alloc_delta_gib", cuda_delta)
        for device, metrics in _cuda_metrics_by_device(event).items():
            device_summary = by_cuda_device[device]
            device_summary["events"] += 1
            _update_max(device_summary, "max_alloc_gib", metrics.get("alloc_gib"))
            _update_max(device_summary, "max_reserved_gib", metrics.get("reserved_gib"))
            _update_max(device_summary, "max_peak_alloc_gib", metrics.get("peak_alloc_gib"))
            _update_max(device_summary, "max_peak_reserved_gib", metrics.get("peak_reserved_gib"))
        fields = event.get("fields")
        if isinstance(fields, Mapping) and isinstance(fields.get("stage_cuda"), Mapping):
            for device, metrics in fields["stage_cuda"].items():
                if not isinstance(metrics, Mapping):
                    continue
                _update_max(
                    by_cuda_device[str(device)],
                    "max_stage_alloc_delta_gib",
                    metrics.get("alloc_gib_delta"),
                )
        if phase == "mark" and isinstance(fields, Mapping) and "plan" in tag.lower():
            plan_key = (execution_phase, tag)
            plan_summary = plan_summaries_by_key.setdefault(
                plan_key,
                {
                    "execution_phase": execution_phase,
                    "tag": tag,
                    "count": 0,
                    "first_time_unix": event.get("time_unix"),
                    "last_time_unix": event.get("time_unix"),
                    "fields": {},
                },
            )
            plan_summary["count"] = int(plan_summary.get("count", 0)) + 1
            plan_summary["last_time_unix"] = event.get("time_unix")
            plan_summary["fields"] = _compact_plan_fields(fields)
        profile_id = event.get("profile_id")
        if profile_id is not None:
            last_by_id[str(profile_id)] = event

        event_rss = event.get("rss_gib")
        if isinstance(event_rss, int | float) and (
            max_rss_event is None or float(event_rss) > float(max_rss_event.get("rss_gib") or 0.0)
        ):
            max_rss_event = event
        if cuda_alloc is not None and (
            max_cuda_alloc_event is None
            or cuda_alloc > float(_max_cuda_alloc_gib(max_cuda_alloc_event) or 0.0)
        ):
            max_cuda_alloc_event = event
        if cuda_peak_alloc is not None and (
            max_cuda_peak_alloc_event is None
            or cuda_peak_alloc
            > float(_max_cuda_peak_alloc_gib(max_cuda_peak_alloc_event) or 0.0)
        ):
            max_cuda_peak_alloc_event = event

        time_unix = event.get("time_unix")
        if isinstance(time_unix, int | float):
            numeric_time = float(time_unix)
            first_time = numeric_time if first_time is None else min(first_time, numeric_time)
            last_time = numeric_time if last_time is None else max(last_time, numeric_time)

    open_stages: list[dict[str, Any]] = []
    for profile_id, start_event in starts.items():
        if profile_id in completed_ids:
            continue
        latest = last_by_id.get(profile_id, start_event)
        open_stages.append(
            {
                "profile_id": profile_id,
                "tag": start_event.get("tag"),
                "started": _event_digest(start_event),
                "latest": _event_digest(latest),
            }
        )
    open_stages.sort(
        key=lambda item: float((item.get("latest") or {}).get("elapsed_s") or 0.0),
        reverse=True,
    )

    tag_summaries = [
        {"tag": tag, **summary}
        for tag, summary in by_tag.items()
    ]
    tag_summaries.sort(
        key=lambda item: (
            float(item.get("max_rss_gib") or 0.0),
            float(item.get("total_end_elapsed_s") or 0.0),
        ),
        reverse=True,
    )
    stage_group_summaries = [
        {"stage_group": group, **summary}
        for group, summary in by_stage_group.items()
    ]
    stage_group_summaries.sort(
        key=lambda item: float(item.get("total_end_elapsed_s") or 0.0),
        reverse=True,
    )
    execution_phase_summaries = [
        {"execution_phase": phase, **summary}
        for phase, summary in by_execution_phase.items()
    ]
    execution_phase_summaries.sort(
        key=lambda item: float(item.get("total_end_elapsed_s") or 0.0),
        reverse=True,
    )
    execution_phase_tag_summaries = [
        {"execution_phase": phase, "tag": tag, **summary}
        for (phase, tag), summary in by_execution_phase_tag.items()
    ]
    execution_phase_tag_summaries.sort(
        key=lambda item: (
            float(item.get("max_rss_gib") or 0.0),
            float(item.get("total_end_elapsed_s") or 0.0),
        ),
        reverse=True,
    )
    execution_phase_stage_group_summaries = [
        {"execution_phase": phase, "stage_group": group, **summary}
        for (phase, group), summary in by_execution_phase_stage_group.items()
    ]
    execution_phase_stage_group_summaries.sort(
        key=lambda item: (
            float(item.get("max_rss_gib") or 0.0),
            float(item.get("total_end_elapsed_s") or 0.0),
        ),
        reverse=True,
    )
    cuda_device_summaries = [
        {"device": device, **summary}
        for device, summary in by_cuda_device.items()
    ]
    cuda_device_summaries.sort(
        key=lambda item: float(item.get("max_peak_alloc_gib") or 0.0),
        reverse=True,
    )
    plan_summaries = list(plan_summaries_by_key.values())
    plan_summaries.sort(
        key=lambda item: float(item.get("last_time_unix") or 0.0),
        reverse=True,
    )

    return {
        "event_count": len(event_list),
        "first_time_unix": first_time,
        "last_time_unix": last_time,
        "duration_s": None if first_time is None or last_time is None else last_time - first_time,
        "max_rss_event": _event_digest(max_rss_event),
        "max_cuda_alloc_event": _event_digest(max_cuda_alloc_event),
        "max_cuda_peak_alloc_event": _event_digest(max_cuda_peak_alloc_event),
        "open_stage_count": len(open_stages),
        "open_stages": open_stages,
        "tag_summaries": tag_summaries,
        "stage_group_summaries": stage_group_summaries,
        "execution_phase_summaries": execution_phase_summaries,
        "execution_phase_tag_summaries": execution_phase_tag_summaries,
        "execution_phase_stage_group_summaries": execution_phase_stage_group_summaries,
        "cuda_device_summaries": cuda_device_summaries,
        "plan_summaries": plan_summaries,
    }


def render_markdown(summary: Mapping[str, Any], *, top: int) -> str:
    """Render a compact Markdown profile summary."""
    tag_summaries = [
        item
        for item in (summary.get("tag_summaries") or [])
        if isinstance(item, Mapping)
    ]

    def tag_runtime(item: Mapping[str, Any]) -> float:
        return float(item.get("total_end_elapsed_s") or 0.0) + float(
            item.get("total_exception_elapsed_s") or 0.0
        )

    def render_tag_table(items: list[Mapping[str, Any]]) -> list[str]:
        table = [
            "| Tag | Events | Ends | Exceptions | Samples | Total End s | Total Exception s | Max RSS GiB | Max CUDA Peak GiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for item in items[:top]:
            table.append(
                "| "
                f"`{item.get('tag')}` | {item.get('events')} | {item.get('ends')} | "
                f"{item.get('exceptions')} | {item.get('samples')} | "
                f"{item.get('total_end_elapsed_s')} | "
                f"{item.get('total_exception_elapsed_s')} | "
                f"{item.get('max_rss_gib')} | "
                f"{item.get('max_cuda_peak_alloc_gib')} |"
            )
        return table

    lines = [
        "# Profile Summary",
        "",
        f"- Events: {summary.get('event_count', 0)}",
        f"- Duration seconds: {summary.get('duration_s')}",
        f"- Open stages: {summary.get('open_stage_count', 0)}",
    ]
    max_rss = summary.get("max_rss_event")
    if isinstance(max_rss, Mapping):
        lines.append(
            "- Max RSS: "
            f"{max_rss.get('rss_gib')} GiB at `{max_rss.get('tag')}` "
            f"phase `{max_rss.get('phase')}`"
        )
    max_cuda = summary.get("max_cuda_peak_alloc_event") or summary.get(
        "max_cuda_alloc_event"
    )
    if isinstance(max_cuda, Mapping):
        lines.append(
            "- Max CUDA peak allocation: "
            f"{max_cuda.get('cuda_peak_alloc_gib', max_cuda.get('cuda_alloc_gib'))} GiB "
            f"at `{max_cuda.get('tag')}` phase `{max_cuda.get('phase')}`"
        )
    lines.extend(["", "## Top Tags By RSS", ""])
    lines.extend(render_tag_table(tag_summaries))
    lines.extend(["", "## Top Tags By Runtime", ""])
    lines.extend(
        render_tag_table(
            sorted(tag_summaries, key=tag_runtime, reverse=True)
        )
    )
    stage_group_summaries = [
        item
        for item in (summary.get("stage_group_summaries") or [])
        if isinstance(item, Mapping)
    ]
    if stage_group_summaries:
        lines.extend(["", "## Stage Groups", ""])
        lines.extend(
            [
                "| Group | Events | Total End s | Total Exception s | Max RSS GiB | Max CUDA Peak GiB |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for item in stage_group_summaries[:top]:
            lines.append(
                "| "
                f"`{item.get('stage_group')}` | {item.get('events')} | "
                f"{item.get('total_end_elapsed_s')} | "
                f"{item.get('total_exception_elapsed_s')} | "
                f"{item.get('max_rss_gib')} | "
                f"{item.get('max_cuda_peak_alloc_gib')} |"
            )
    execution_phase_summaries = [
        item
        for item in (summary.get("execution_phase_summaries") or [])
        if isinstance(item, Mapping)
    ]
    if execution_phase_summaries:
        lines.extend(["", "## Execution Phases", ""])
        lines.extend(
            [
                "| Phase | Events | Total End s | Total Exception s | Max RSS GiB | Max CUDA Peak GiB |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for item in execution_phase_summaries[:top]:
            lines.append(
                "| "
                f"`{item.get('execution_phase')}` | {item.get('events')} | "
                f"{item.get('total_end_elapsed_s')} | "
                f"{item.get('total_exception_elapsed_s')} | "
                f"{item.get('max_rss_gib')} | "
                f"{item.get('max_cuda_peak_alloc_gib')} |"
            )
    execution_phase_tag_summaries = [
        item
        for item in (summary.get("execution_phase_tag_summaries") or [])
        if isinstance(item, Mapping)
    ]
    if execution_phase_tag_summaries:
        lines.extend(["", "## Phase Tags", ""])
        lines.extend(
            [
                "| Phase | Tag | Events | Total End s | Total Exception s | Max RSS GiB | Max CUDA Peak GiB |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for item in execution_phase_tag_summaries[:top]:
            lines.append(
                "| "
                f"`{item.get('execution_phase')}` | `{item.get('tag')}` | "
                f"{item.get('events')} | "
                f"{item.get('total_end_elapsed_s')} | "
                f"{item.get('total_exception_elapsed_s')} | "
                f"{item.get('max_rss_gib')} | "
                f"{item.get('max_cuda_peak_alloc_gib')} |"
            )
    execution_phase_stage_group_summaries = [
        item
        for item in (summary.get("execution_phase_stage_group_summaries") or [])
        if isinstance(item, Mapping)
    ]
    if execution_phase_stage_group_summaries:
        lines.extend(["", "## Phase Stage Groups", ""])
        lines.extend(
            [
                "| Phase | Group | Events | Total End s | Total Exception s | Max RSS GiB | Max CUDA Peak GiB |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for item in execution_phase_stage_group_summaries[:top]:
            lines.append(
                "| "
                f"`{item.get('execution_phase')}` | `{item.get('stage_group')}` | "
                f"{item.get('events')} | "
                f"{item.get('total_end_elapsed_s')} | "
                f"{item.get('total_exception_elapsed_s')} | "
                f"{item.get('max_rss_gib')} | "
                f"{item.get('max_cuda_peak_alloc_gib')} |"
            )
    cuda_device_summaries = [
        item
        for item in (summary.get("cuda_device_summaries") or [])
        if isinstance(item, Mapping)
    ]
    if cuda_device_summaries:
        lines.extend(["", "## CUDA Devices", ""])
        lines.extend(
            [
                "| Device | Events | Max Alloc GiB | Max Reserved GiB | Max Peak Alloc GiB | Max Stage Alloc Delta GiB |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for item in cuda_device_summaries[:top]:
            lines.append(
                "| "
                f"`{item.get('device')}` | {item.get('events')} | "
                f"{item.get('max_alloc_gib')} | "
                f"{item.get('max_reserved_gib')} | "
                f"{item.get('max_peak_alloc_gib')} | "
                f"{item.get('max_stage_alloc_delta_gib')} |"
            )
    plan_summaries = [
        item
        for item in (summary.get("plan_summaries") or [])
        if isinstance(item, Mapping)
    ]
    if plan_summaries:
        lines.extend(["", "## Plan Summaries", ""])
        lines.extend(
            [
                "| Phase | Tag | Count | Fields |",
                "|---|---|---:|---|",
            ]
        )
        for item in plan_summaries[:top]:
            fields = item.get("fields") if isinstance(item.get("fields"), Mapping) else {}
            lines.append(
                "| "
                f"`{item.get('execution_phase')}` | `{item.get('tag')}` | "
                f"{item.get('count')} | "
                f"`{json.dumps(fields, sort_keys=True, separators=(',', ':'))}` |"
            )
    open_stages = summary.get("open_stages") or []
    if open_stages:
        lines.extend(["", "## Open Stages", ""])
        for item in list(open_stages)[:top]:
            if not isinstance(item, Mapping):
                continue
            latest = item.get("latest") if isinstance(item.get("latest"), Mapping) else {}
            lines.append(
                "- "
                f"`{item.get('tag')}` "
                f"elapsed={latest.get('elapsed_s')} "
                f"rss={latest.get('rss_gib')}"
            )
    lines.append("")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("profile_jsonl", type=Path)
    parser.add_argument("--output", type=Path, help="Write JSON summary to this path.")
    parser.add_argument("--markdown", type=Path, help="Write Markdown summary to this path.")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument(
        "--strict-jsonl",
        action="store_true",
        help="Fail on invalid JSONL lines instead of skipping truncated tail records.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = summarize_profile_events(
        _read_events(args.profile_jsonl, skip_invalid_lines=not args.strict_jsonl)
    )
    summary["profile_jsonl_path"] = str(args.profile_jsonl)
    summary["profile_jsonl_sha256"] = sha256_file(args.profile_jsonl)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(summary, top=args.top), encoding="utf-8")
    if args.output is None and args.markdown is None:
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
