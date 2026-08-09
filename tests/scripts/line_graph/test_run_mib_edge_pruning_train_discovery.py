from __future__ import annotations

from pathlib import Path
import sys
from types import ModuleType

import pytest

from scripts.line_graph import run_mib_edge_pruning_train_discovery as script


def _native_module(calls: list[tuple[str, dict[str, object]]]) -> ModuleType:
    module = ModuleType("fake_native_run_ep")

    def build_dataset(*_args, **kwargs):
        calls.append(("dataset", dict(kwargs)))
        return kwargs

    def callback(*_args, **kwargs):
        calls.append(("callback", dict(kwargs)))
        return kwargs

    module.build_dataset = build_dataset
    module.CMDCPRCallback = callback
    return module


def test_train_only_contract_redirects_all_discovery_consumers_to_train():
    calls: list[tuple[str, dict[str, object]]] = []
    module = _native_module(calls)
    script.install_train_only_discovery_contract(module, support_size=100)

    module.build_dataset(split="train", num_examples=100)
    module.build_dataset(split="validation", num_examples=100)
    module.CMDCPRCallback(split="validation", num_examples=100)

    assert calls == [
        ("dataset", {"split": "train", "num_examples": 100}),
        ("dataset", {"split": "train", "num_examples": 100}),
        ("callback", {"split": "train", "num_examples": 100}),
    ]


@pytest.mark.parametrize(
    ("consumer", "kwargs", "message"),
    [
        ("build_dataset", {"split": "test", "num_examples": 100}, "split"),
        (
            "build_dataset",
            {"split": "validation", "num_examples": 99},
            "flat discovery budget",
        ),
        (
            "CMDCPRCallback",
            {"split": "train", "num_examples": 100},
            "split contract",
        ),
        (
            "CMDCPRCallback",
            {"split": "validation", "num_examples": 99},
            "flat discovery budget",
        ),
    ],
)
def test_train_only_contract_fails_closed_on_upstream_protocol_drift(
    consumer,
    kwargs,
    message,
):
    module = _native_module([])
    script.install_train_only_discovery_contract(module, support_size=100)

    with pytest.raises(RuntimeError, match=message):
        getattr(module, consumer)(**kwargs)


@pytest.mark.parametrize(
    "native_argv",
    [
        ["--num-examples", "99", "--num_cmd_examples", "100"],
        ["--num-examples", "100", "--num_cmd_examples", "99"],
        ["--num-examples", "100"],
        [
            "--num-examples",
            "100",
            "--num-examples",
            "100",
            "--num_cmd_examples",
            "100",
        ],
    ],
)
def test_native_budget_arguments_must_match_exactly_once(native_argv):
    with pytest.raises(ValueError):
        script._validate_native_budget_arguments(native_argv, support_size=100)


def test_native_budget_arguments_accept_flat_budget():
    script._validate_native_budget_arguments(
        ["--num-examples", "100", "--num_cmd_examples", "100"],
        support_size=100,
    )


def test_parse_args_separates_adapter_and_native_arguments():
    adapter_args, native_argv = script.parse_args(
        [
            "--native-repo",
            "native",
            "--support-size",
            "100",
            "--",
            "--models",
            "gpt2",
        ]
    )

    assert adapter_args.native_repo == "native"
    assert adapter_args.support_size == 100
    assert native_argv == ["--models", "gpt2"]


def test_parse_args_rejects_noncanonical_direct_budget():
    with pytest.raises(ValueError, match="support_size=100"):
        script.parse_args(
            [
                "--native-repo",
                "native",
                "--support-size",
                "50",
                "--",
                "--models",
                "gpt2",
            ]
        )


@pytest.mark.parametrize("support_size", [50, 101, 0, True])
def test_install_contract_rejects_noncanonical_direct_budget(support_size):
    with pytest.raises(ValueError, match="support_size=100"):
        script.install_train_only_discovery_contract(
            _native_module([]),
            support_size=support_size,
        )


def test_normalized_source_hash_is_independent_of_line_endings(tmp_path):
    lf_path = tmp_path / "lf.py"
    crlf_path = tmp_path / "crlf.py"
    lf_path.write_bytes(b"first\nsecond\n")
    crlf_path.write_bytes(b"first\r\nsecond\r\n")

    assert script.normalized_source_sha256(lf_path) == (
        script.normalized_source_sha256(crlf_path)
    )


def test_pinned_run_ep_source_matches_reviewed_hash():
    native_source = (
        Path(__file__).parents[3]
        / "submodules"
        / "mib-circuit-track"
        / "scripts"
        / "run_ep.py"
    )
    if not native_source.is_file():
        pytest.skip("MIB dependency is not initialized.")

    assert script.normalized_source_sha256(native_source) == (
        script.EXPECTED_RUN_EP_SHA256
    )


def test_verify_native_checkout_requires_hash_commit_and_clean_tree(
    tmp_path,
    monkeypatch,
):
    native_repo = tmp_path / "native"
    run_ep = native_repo / "scripts" / "run_ep.py"
    run_ep.parent.mkdir(parents=True)
    run_ep.write_text("placeholder\n", encoding="utf-8")
    monkeypatch.setattr(
        script,
        "normalized_source_sha256",
        lambda _path: script.EXPECTED_RUN_EP_SHA256,
    )
    git_outputs = iter([script.EXPECTED_NATIVE_MIB_COMMIT, ""])
    monkeypatch.setattr(script, "_git_stdout", lambda *_args: next(git_outputs))

    assert script.verify_native_checkout(native_repo) == {
        "repository": script.NATIVE_MIB_REPOSITORY,
        "git_commit": script.EXPECTED_NATIVE_MIB_COMMIT,
        "run_ep_sha256": script.EXPECTED_RUN_EP_SHA256,
    }


def test_run_native_train_discovery_installs_contract_before_main(
    tmp_path,
    monkeypatch,
):
    calls: list[tuple[str, object]] = []
    module = _native_module([])

    def native_main():
        calls.append(("argv", tuple(sys.argv)))
        module.build_dataset(split="validation", num_examples=100)
        module.CMDCPRCallback(split="validation", num_examples=100)

    module.main = native_main
    monkeypatch.setattr(
        script,
        "verify_native_checkout",
        lambda native_repo: calls.append(("verify", native_repo)),
    )
    monkeypatch.setattr(script, "load_native_run_ep", lambda _native_repo: module)
    original_argv = sys.argv

    script.run_native_train_discovery(
        native_repo=tmp_path,
        support_size=100,
        native_argv=["--num-examples", "100", "--num_cmd_examples", "100"],
    )

    assert calls[0] == ("verify", tmp_path)
    assert calls[1][0] == "argv"
    assert calls[1][1][0] == "run_ep.py"
    assert sys.argv is original_argv
