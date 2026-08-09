"""Progress logging helpers for long-running cluster jobs."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator, Optional


def progress_logging_enabled() -> bool:
    value = os.getenv("MI_PROGRESS_LOG", "")
    return value.lower() not in {"", "0", "false", "no"}


def safe_len(obj: Any) -> Optional[int]:
    """Best-effort ``len()`` helper for iterables that may not expose length."""
    try:
        return len(obj)
    except (TypeError, AttributeError):
        return None


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def progress_log(message: str) -> None:
    """Emit a timestamped progress log line when enabled."""
    if not progress_logging_enabled():
        return
    print(f"[progress {_timestamp()}] {message}", flush=True)


@contextmanager
def progress_stage(label: str, *, details: Optional[str] = None) -> Iterator[None]:
    """Log a stage start/end pair with elapsed time when enabled."""
    if not progress_logging_enabled():
        yield
        return

    suffix = f" ({details})" if details else ""
    start = time.perf_counter()
    progress_log(f"{label} start{suffix}")
    try:
        yield
    except Exception as exc:
        elapsed = time.perf_counter() - start
        progress_log(f"{label} failed after {elapsed:.1f}s: {exc}")
        raise
    else:
        elapsed = time.perf_counter() - start
        progress_log(f"{label} done in {elapsed:.1f}s")
