#!/usr/bin/env python3
"""Run pytest with the repository's verbosity, reporting, and live-logging defaults."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time


def _timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _has_capture_override(argv: list[str]) -> bool:
    return "-s" in argv or any(arg.startswith("--capture") for arg in argv)


def _has_verbosity_override(argv: list[str]) -> bool:
    verbosity_flags = {"-v", "-vv", "-vvv", "-q", "-qq"}
    return any(arg in verbosity_flags for arg in argv)


def _has_report_override(argv: list[str]) -> bool:
    return any(arg.startswith("-r") and len(arg) > 2 for arg in argv)


def _has_durations_override(argv: list[str]) -> bool:
    return any(arg.startswith("--durations") for arg in argv)


def _has_log_cli_override(argv: list[str]) -> bool:
    for idx, arg in enumerate(argv):
        if arg != "-o" or idx + 1 >= len(argv):
            continue
        option = argv[idx + 1]
        if option.startswith("log_cli=") or option.startswith("log_cli_level="):
            return True
    return False


def _build_pytest_argv(argv: list[str]) -> list[str]:
    pytest_argv = list(argv)
    if not _has_capture_override(pytest_argv):
        pytest_argv.append("-s")
    if not _has_verbosity_override(pytest_argv):
        pytest_argv.append("-vv")
    if not _has_report_override(pytest_argv):
        pytest_argv.append("-rA")
    if not _has_durations_override(pytest_argv):
        pytest_argv.append("--durations=20")
    if not _has_log_cli_override(pytest_argv):
        pytest_argv.extend(["-o", "log_cli=true", "-o", "log_cli_level=INFO"])
    return pytest_argv


def main(argv: list[str]) -> int:
    if not argv:
        print("Usage: python scripts/run_pytest.py <pytest args...>", file=sys.stderr)
        return 2

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONFAULTHANDLER", "1")
    env.setdefault("MI_PROGRESS_LOG", "1")
    env.setdefault("TQDM_MININTERVAL", "2")
    env.pop("TRANSFORMERS_CACHE", None)

    pytest_argv = _build_pytest_argv(argv)
    cmd = [sys.executable, "-m", "pytest", *pytest_argv]

    start = time.perf_counter()
    print(f"[run_pytest {_timestamp()}] cwd={os.getcwd()}", flush=True)
    print(f"[run_pytest {_timestamp()}] python={sys.executable}", flush=True)
    print(
        f"[run_pytest {_timestamp()}] env: "
        f"MI_PROGRESS_LOG={env['MI_PROGRESS_LOG']} "
        f"PYTHONUNBUFFERED={env['PYTHONUNBUFFERED']} "
        f"PYTHONFAULTHANDLER={env['PYTHONFAULTHANDLER']}",
        flush=True,
    )
    print(
        f"[run_pytest {_timestamp()}] command="
        f"{' '.join(shlex.quote(part) for part in cmd)}",
        flush=True,
    )

    completed = subprocess.run(cmd, check=False, env=env)
    elapsed = time.perf_counter() - start
    print(
        f"[run_pytest {_timestamp()}] finished exit_code={completed.returncode} "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
