"""Print timestamped progress messages if ``MI_PROGRESS_LOG`` is set to a value other than an empty string, ``0``, ``false``, or ``no``."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime


def progress_logging_enabled() -> bool:
    value = os.getenv("MI_PROGRESS_LOG", "")
    return value.lower() not in {"", "0", "false", "no"}


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def progress_log(message: str) -> None:
    """Print ``message`` with a timestamp if progress logging is enabled."""
    if not progress_logging_enabled():
        return
    print(f"[progress {_timestamp()}] {message}", flush=True)


@contextmanager
def progress_stage(label: str, *, details: str | None = None) -> Iterator[None]:
    """Log the start and end of a stage with its elapsed time if logging is enabled."""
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
