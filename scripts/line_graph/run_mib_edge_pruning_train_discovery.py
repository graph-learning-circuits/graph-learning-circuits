"""Run Edge Pruning discovery on the training split, without consulting validation data."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Callable, Iterator, Sequence


NATIVE_MIB_REPOSITORY = "cisnlp/MIB-circuit-track"
EXPECTED_NATIVE_MIB_COMMIT = "c18eb530f6443769405de309ea73e675d0826742"
EXPECTED_RUN_EP_SHA256 = (
    "b022f75e02739e45e82a37d5589a36b10370a354f8f04ff13291b4de156325ec"
)
DISCOVERY_ADAPTER_ID = "pinned_cisnlp_run_ep_train_only"
DISCOVERY_SPLIT = "train"
UPSTREAM_INTERNAL_EVALUATION_SPLIT = "validation"
CANONICAL_DISCOVERY_BUDGET = 100


def parse_args(
    argv: Sequence[str] | None = None,
) -> tuple[argparse.Namespace, list[str]]:
    """Parse adapter arguments and retain the native ``run_ep.py`` arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the pinned cisnlp Edge Pruning implementation while restricting "
            "optimization and discovery-time monitoring to filtered train data."
        )
    )
    parser.add_argument("--native-repo", required=True)
    parser.add_argument("--support-size", type=int, required=True)
    parsed, native_argv = parser.parse_known_args(argv)
    if native_argv[:1] == ["--"]:
        native_argv = native_argv[1:]
    if not native_argv:
        raise ValueError("Native run_ep.py arguments must not be empty.")
    validate_discovery_budget(parsed.support_size)
    return parsed, native_argv


def verify_native_checkout(native_repo: Path) -> dict[str, str]:
    """Require the exact clean native dependency reviewed by this adapter."""
    native_repo = native_repo.resolve()
    run_ep_path = native_repo / "scripts" / "run_ep.py"
    if not run_ep_path.is_file():
        raise FileNotFoundError(f"Pinned native run_ep.py is missing: {run_ep_path}")
    observed_hash = normalized_source_sha256(run_ep_path)
    if observed_hash != EXPECTED_RUN_EP_SHA256:
        raise RuntimeError(
            "Native run_ep.py does not match the reviewed pinned source: "
            f"expected={EXPECTED_RUN_EP_SHA256} observed={observed_hash}."
        )
    observed_commit = _git_stdout(native_repo, "rev-parse", "HEAD")
    if observed_commit != EXPECTED_NATIVE_MIB_COMMIT:
        raise RuntimeError(
            "Native MIB checkout does not match the reviewed gitlink: "
            f"expected={EXPECTED_NATIVE_MIB_COMMIT} observed={observed_commit}."
        )
    status = _git_stdout(
        native_repo,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )
    if status:
        raise RuntimeError(
            "Native MIB checkout must be clean before Edge Pruning discovery; "
            f"git status reported {status!r}."
        )
    return {
        "repository": NATIVE_MIB_REPOSITORY,
        "git_commit": observed_commit,
        "run_ep_sha256": observed_hash,
    }


def normalized_source_sha256(path: Path) -> str:
    """Hash UTF-8 source with platform line endings normalized to LF."""
    source = path.read_text(encoding="utf-8")
    normalized = source.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_native_run_ep(native_repo: Path) -> ModuleType:
    """Load the reviewed native entry point as a module."""
    native_repo = native_repo.resolve()
    for dependency_path in (
        native_repo,
        native_repo / "EAP-IG" / "src",
    ):
        value = str(dependency_path)
        if value not in sys.path:
            sys.path.insert(0, value)
    run_ep_path = native_repo / "scripts" / "run_ep.py"
    spec = importlib.util.spec_from_file_location(
        "_mib_pinned_native_run_ep",
        run_ep_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load native run_ep.py from {run_ep_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_train_only_discovery_contract(
    native_module: ModuleType,
    *,
    support_size: int,
) -> None:
    """Redirect native discovery-time evaluation to the train support pool."""
    validate_discovery_budget(support_size)
    native_build_dataset = _required_callable(native_module, "build_dataset")
    native_callback = _required_callable(native_module, "CMDCPRCallback")

    def build_train_only_dataset(*args, **kwargs):
        split = kwargs.get("split")
        if split not in {DISCOVERY_SPLIT, UPSTREAM_INTERNAL_EVALUATION_SPLIT}:
            raise RuntimeError(
                "Pinned run_ep.py requested an unexpected discovery-time split: "
                f"{split!r}."
            )
        num_examples = kwargs.get("num_examples")
        if type(num_examples) is not int or num_examples != support_size:
            raise RuntimeError(
                "Pinned run_ep.py must use the exact flat discovery budget for "
                f"every dataset build: expected={support_size} "
                f"observed={num_examples!r}."
            )
        kwargs["split"] = DISCOVERY_SPLIT
        return native_build_dataset(*args, **kwargs)

    def build_train_only_callback(*args, **kwargs):
        split = kwargs.get("split")
        if split != UPSTREAM_INTERNAL_EVALUATION_SPLIT:
            raise RuntimeError(
                "Pinned run_ep.py changed its internal CMD/CPR split contract: "
                f"expected={UPSTREAM_INTERNAL_EVALUATION_SPLIT!r} "
                f"observed={split!r}."
            )
        num_examples = kwargs.get("num_examples")
        if type(num_examples) is not int or num_examples != support_size:
            raise RuntimeError(
                "Pinned run_ep.py must use the exact flat discovery budget for "
                f"internal CMD/CPR: expected={support_size} "
                f"observed={num_examples!r}."
            )
        kwargs["split"] = DISCOVERY_SPLIT
        return native_callback(*args, **kwargs)

    native_module.build_dataset = build_train_only_dataset
    native_module.CMDCPRCallback = build_train_only_callback


def run_native_train_discovery(
    *,
    native_repo: Path,
    support_size: int,
    native_argv: Sequence[str],
) -> None:
    """Verify, constrain, and execute the pinned native Edge Pruning runner."""
    validate_discovery_budget(support_size)
    verify_native_checkout(native_repo)
    _validate_native_budget_arguments(native_argv, support_size=support_size)
    native_module = load_native_run_ep(native_repo)
    install_train_only_discovery_contract(
        native_module,
        support_size=support_size,
    )
    native_main = _required_callable(native_module, "main")
    with _native_argv(native_argv):
        native_main()


def _validate_native_budget_arguments(
    native_argv: Sequence[str],
    *,
    support_size: int,
) -> None:
    validate_discovery_budget(support_size)
    for flag in ("--num-examples", "--num_cmd_examples"):
        observed = _single_integer_argument(native_argv, flag)
        if observed != support_size:
            raise ValueError(
                f"{flag} must equal the flat discovery budget {support_size}; "
                f"observed {observed}."
            )


def validate_discovery_budget(support_size: int) -> int:
    """Require the organizer-native flat discovery budget."""
    if type(support_size) is not int or support_size != CANONICAL_DISCOVERY_BUDGET:
        raise ValueError(
            "Canonical native MIB Edge Pruning discovery requires "
            f"support_size={CANONICAL_DISCOVERY_BUDGET}."
        )
    return support_size


def _single_integer_argument(argv: Sequence[str], flag: str) -> int:
    positions = [index for index, value in enumerate(argv) if value == flag]
    if len(positions) != 1:
        raise ValueError(f"Native arguments must contain {flag} exactly once.")
    position = positions[0]
    if position + 1 >= len(argv):
        raise ValueError(f"Native argument {flag} requires an integer value.")
    try:
        return int(argv[position + 1])
    except ValueError as exc:
        raise ValueError(f"Native argument {flag} requires an integer value.") from exc


def _required_callable(module: ModuleType, name: str) -> Callable:
    value = getattr(module, name, None)
    if not callable(value):
        raise RuntimeError(f"Pinned run_ep.py must define callable {name}.")
    return value


def _git_stdout(repository: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


@contextmanager
def _native_argv(argv: Sequence[str]) -> Iterator[None]:
    original_argv = sys.argv
    sys.argv = ["run_ep.py", *argv]
    try:
        yield
    finally:
        sys.argv = original_argv


def main() -> None:
    adapter_args, native_argv = parse_args()
    run_native_train_discovery(
        native_repo=Path(adapter_args.native_repo),
        support_size=adapter_args.support_size,
        native_argv=native_argv,
    )


if __name__ == "__main__":
    main()
