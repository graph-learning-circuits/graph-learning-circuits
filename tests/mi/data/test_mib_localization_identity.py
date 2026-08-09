from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from mi.data.mib import MIBTask
from mi.data.mib_localization_identity import (
    MIB_LOCALIZATION_IDENTITY_METADATA_FIELD,
    MIB_LOCALIZATION_PREFIX_RULE,
    MIB_LOCALIZATION_PUBLIC_TEST_ORDER,
    MIBLocalizationIdentity,
    build_mib_localization_identity,
    repository_localization_source_identity,
    require_mib_localization_identity,
    validate_mib_runtime_localization_identity,
)
from mi.evaluation.official_mib_api import official_mib_source_identity


_SOURCE_COMMIT = "a" * 40
_SOURCE_TREE = "b" * 40
_MODEL_REVISION = "c" * 40
_TOKENIZER_REVISION = "d" * 40


class _DatasetWrapper:
    dataset = SimpleNamespace(_fingerprint="filtered-public-test-fingerprint")

    def __len__(self) -> int:
        return 71


def _identity(
    *,
    task_id: str = "gpt2_ioi",
    total_count: int = 317,
    realized_count: int = 100,
) -> MIBLocalizationIdentity:
    evaluator = official_mib_source_identity()
    return MIBLocalizationIdentity(
        task_id=task_id,
        source_commit=_SOURCE_COMMIT,
        source_tree=_SOURCE_TREE,
        mib_gitlink=evaluator["mib_fork_commit"],
        model_id="openai-community/gpt2",
        model_revision=_MODEL_REVISION,
        tokenizer_id="openai-community/gpt2",
        tokenizer_revision=_TOKENIZER_REVISION,
        evaluator_identity=tuple(sorted(evaluator.items())),
        public_test_fingerprint="filtered-public-test-fingerprint",
        public_test_total_count=total_count,
        public_test_order=MIB_LOCALIZATION_PUBLIC_TEST_ORDER,
        prefix_rule=MIB_LOCALIZATION_PREFIX_RULE,
        realized_count=realized_count,
    )


def test_filtered_dataset_identity_does_not_retain_identity_only_cache_entry():
    task = MIBTask(task_id="gpt2_ioi", model_name="gpt2", task_name="ioi")
    wrapper = _DatasetWrapper()

    def _get_dataset(split, num_examples=None):
        assert (split, num_examples) == ("test", None)
        task._datasets["test_None"] = wrapper
        return wrapper

    task.get_dataset = _get_dataset

    assert task.get_filtered_dataset_identity("test") == (
        "filtered-public-test-fingerprint",
        71,
    )
    assert "test_None" not in task._datasets


def test_filtered_dataset_identity_preserves_existing_full_split_cache_entry():
    task = MIBTask(task_id="gpt2_ioi", model_name="gpt2", task_name="ioi")
    wrapper = _DatasetWrapper()
    task._datasets["test_None"] = wrapper
    task.get_dataset = lambda split, num_examples=None: task._datasets[
        f"{split}_{num_examples}"
    ]

    assert task.get_filtered_dataset_identity("test") == (
        "filtered-public-test-fingerprint",
        71,
    )
    assert task._datasets["test_None"] is wrapper


def test_localization_identity_round_trips_as_one_compact_manifest_block():
    identity = _identity()
    metadata = {
        MIB_LOCALIZATION_IDENTITY_METADATA_FIELD: identity.to_metadata(),
    }

    assert require_mib_localization_identity(metadata) == identity
    assert set(identity.to_metadata()) == {
        "schema_version",
        "task_id",
        "source",
        "model",
        "tokenizer",
        "evaluator",
        "public_test",
    }


@pytest.mark.parametrize(
    ("container", "field_name", "replacement"),
    [
        ("source", "commit", "main"),
        ("source", "tree", ""),
        ("source", "mib_gitlink", "b" * 39),
        ("model", "revision", "latest"),
        ("tokenizer", "revision", "d" * 39),
    ],
)
def test_localization_identity_rejects_mutable_source_fields(
    container: str,
    field_name: str,
    replacement: object,
) -> None:
    metadata = _identity().to_metadata()
    nested = dict(metadata[container])
    nested[field_name] = replacement
    metadata[container] = nested

    with pytest.raises(ValueError, match="MIB localization identity field"):
        MIBLocalizationIdentity.from_metadata(metadata)


def test_localization_identity_requires_exact_schema_and_fields() -> None:
    metadata = _identity().to_metadata()
    metadata["schema_version"] = 2
    with pytest.raises(ValueError, match="requires schema version 1"):
        MIBLocalizationIdentity.from_metadata(metadata)

    metadata = _identity().to_metadata()
    del metadata["tokenizer"]
    with pytest.raises(ValueError, match="has keys"):
        MIBLocalizationIdentity.from_metadata(metadata)

    metadata = _identity().to_metadata()
    metadata["unexpected"] = True
    with pytest.raises(ValueError, match="has keys"):
        MIBLocalizationIdentity.from_metadata(metadata)


@pytest.mark.parametrize(
    ("total_count", "realized_count"),
    [
        (317, 99),
        (43, 42),
        (43, 100),
    ],
)
def test_localization_identity_requires_complete_canonical_prefix(
    total_count: int,
    realized_count: int,
) -> None:
    with pytest.raises(ValueError, match="min\\(100, public_test_total_count\\)"):
        _identity(
            total_count=total_count,
            realized_count=realized_count,
        )


def test_localization_identity_requires_evaluator_commit_to_match_gitlink():
    evaluator = dict(official_mib_source_identity())
    evaluator["mib_fork_commit"] = "e" * 40

    with pytest.raises(ValueError, match="does not match"):
        replace(
            _identity(),
            evaluator_identity=tuple(sorted(evaluator.items())),
        )


def test_localization_identity_requires_complete_official_evaluator_identity():
    metadata = _identity().to_metadata()
    evaluator = dict(metadata["evaluator"])
    del evaluator["metrics_git_blob"]
    metadata["evaluator"] = evaluator

    with pytest.raises(ValueError, match="authenticated official MIB"):
        MIBLocalizationIdentity.from_metadata(metadata)


def test_localization_identity_builder_reads_only_full_filtered_public_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    evaluator = official_mib_source_identity()
    task = SimpleNamespace(
        task_id="gpt2_ioi",
        task_name="ioi",
        dataset_id="mib-bench/ioi",
        get_filtered_dataset_identity=lambda split: (
            calls.append(split) or "full-filtered-public-test",
            317,
        ),
    )
    monkeypatch.setattr(
        "mi.data.mib_localization_identity.repository_localization_source_identity",
        lambda repository_root=None: (
            _SOURCE_COMMIT,
            _SOURCE_TREE,
            evaluator["mib_fork_commit"],
        ),
    )
    monkeypatch.setattr(
        "mi.data.mib_localization_identity._model_identity",
        lambda _task: ("openai-community/gpt2", _MODEL_REVISION),
    )
    monkeypatch.setattr(
        "mi.data.mib_localization_identity._tokenizer_identity",
        lambda _task: ("openai-community/gpt2", _TOKENIZER_REVISION),
    )

    identity = build_mib_localization_identity(task, realized_count=100)

    assert calls == ["test"]
    assert identity.public_test_total_count == 317
    assert identity.realized_count == 100


def test_localization_identity_builder_rejects_mutable_model_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = SimpleNamespace(
        task_id="gpt2_ioi",
        hf_model_name="openai-community/gpt2",
        model_revision="main",
    )

    from mi.data import mib_localization_identity as identity_module

    with pytest.raises(ValueError, match="model_revision"):
        identity_module._model_identity(task)


def test_model_and_tokenizer_identity_record_resolved_hugging_face_revisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mi.data import mib_localization_identity as identity_module

    task = SimpleNamespace(
        task_id="gpt2_ioi",
        hf_model_name="gpt2-small",
        model=SimpleNamespace(
            cfg=SimpleNamespace(
                model_name="gpt2-small",
                tokenizer_name="gpt2",
            )
        ),
        tokenizer=SimpleNamespace(
            name_or_path="gpt2",
            init_kwargs={"_commit_hash": _TOKENIZER_REVISION},
        ),
    )

    def _cached_identity(repo_ids, filenames):
        assert repo_ids == ("gpt2-small", "gpt2")
        assert "config.json" in filenames
        return "gpt2", _MODEL_REVISION

    monkeypatch.setattr(
        identity_module,
        "_cached_huggingface_revision",
        _cached_identity,
    )

    assert identity_module._model_identity(task) == (
        "gpt2",
        _MODEL_REVISION,
    )
    assert identity_module._tokenizer_identity(task) == (
        "gpt2",
        _TOKENIZER_REVISION,
    )


def test_runtime_localization_identity_allows_distinct_consumer_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _identity()
    task = object()
    observed = replace(
        expected,
        source_commit="e" * 40,
        source_tree="f" * 40,
    )

    def _build(_task, *, realized_count):
        assert _task is task
        assert realized_count == 100
        return observed

    monkeypatch.setattr(
        "mi.data.mib_localization_identity.build_mib_localization_identity",
        _build,
    )

    validate_mib_runtime_localization_identity(task, expected)


@pytest.mark.parametrize(
    ("field_name", "replacement"),
    [
        ("task_id", "different_task"),
        ("model_id", "different/model"),
        ("model_revision", "e" * 40),
        ("tokenizer_id", "different/tokenizer"),
        ("tokenizer_revision", "e" * 40),
        ("public_test_fingerprint", "drifted-public-test-fingerprint"),
        ("public_test_total_count", 318),
    ],
)
def test_runtime_localization_identity_rejects_bank_semantic_drift(
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    replacement: object,
) -> None:
    expected = _identity()
    task = object()
    observed = replace(expected, **{field_name: replacement})

    monkeypatch.setattr(
        "mi.data.mib_localization_identity.build_mib_localization_identity",
        lambda _task, *, realized_count: observed,
    )

    with pytest.raises(ValueError, match="does not match"):
        validate_mib_runtime_localization_identity(task, expected)


def _materialized_submodule(tmp_path: Path) -> Path:
    submodule_root = tmp_path / "submodules" / "mib-circuit-track"
    submodule_root.mkdir(parents=True)
    (submodule_root / ".git").write_text("gitdir: elsewhere", encoding="utf-8")
    return submodule_root


def test_repository_identity_reads_clean_commit_tree_and_pinned_gitlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submodule_root = _materialized_submodule(tmp_path)
    gitlink = official_mib_source_identity()["mib_fork_commit"]
    status_roots: list[Path] = []

    def _status(repository_root, *args):
        status_roots.append(Path(repository_root))
        return ""

    def _stdout(repository_root, *args):
        root = Path(repository_root)
        if root == submodule_root:
            assert args == ("rev-parse", "HEAD")
            return gitlink
        if args == ("rev-parse", "HEAD"):
            return _SOURCE_COMMIT
        if args == ("rev-parse", "HEAD^{tree}"):
            return _SOURCE_TREE
        assert args == (
            "ls-tree",
            "HEAD",
            "--",
            "submodules/mib-circuit-track",
        )
        return (
            "160000 commit "
            f"{gitlink}\tsubmodules/mib-circuit-track"
        )

    monkeypatch.setattr(
        "mi.data.mib_localization_identity._git_status",
        _status,
    )
    monkeypatch.setattr(
        "mi.data.mib_localization_identity._git_stdout",
        _stdout,
    )

    assert repository_localization_source_identity(tmp_path) == (
        _SOURCE_COMMIT,
        _SOURCE_TREE,
        gitlink,
    )
    assert status_roots == [tmp_path.resolve(), submodule_root]


def test_repository_identity_rejects_dirty_parent_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mi.data.mib_localization_identity._git_status",
        lambda repository_root, *args: " M src/mi/data/mib.py",
    )

    with pytest.raises(RuntimeError, match="clean tracked source tree"):
        repository_localization_source_identity(tmp_path)


def test_repository_identity_rejects_uninitialized_dependency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gitlink = official_mib_source_identity()["mib_fork_commit"]
    responses = iter(
        (
            _SOURCE_COMMIT,
            _SOURCE_TREE,
            f"160000 commit {gitlink}\tsubmodules/mib-circuit-track",
        )
    )
    monkeypatch.setattr(
        "mi.data.mib_localization_identity._git_status",
        lambda repository_root, *args: "",
    )
    monkeypatch.setattr(
        "mi.data.mib_localization_identity._git_stdout",
        lambda repository_root, *args: next(responses),
    )

    with pytest.raises(RuntimeError, match="initialized dependency"):
        repository_localization_source_identity(tmp_path)


def test_repository_identity_rejects_dependency_head_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submodule_root = _materialized_submodule(tmp_path)
    gitlink = official_mib_source_identity()["mib_fork_commit"]

    def _stdout(repository_root, *args):
        root = Path(repository_root)
        if root == submodule_root:
            return "e" * 40
        if args == ("rev-parse", "HEAD"):
            return _SOURCE_COMMIT
        if args == ("rev-parse", "HEAD^{tree}"):
            return _SOURCE_TREE
        return (
            "160000 commit "
            f"{gitlink}\tsubmodules/mib-circuit-track"
        )

    monkeypatch.setattr(
        "mi.data.mib_localization_identity._git_status",
        lambda repository_root, *args: "",
    )
    monkeypatch.setattr(
        "mi.data.mib_localization_identity._git_stdout",
        _stdout,
    )

    with pytest.raises(RuntimeError, match="does not match"):
        repository_localization_source_identity(tmp_path)


def test_repository_identity_rejects_dirty_dependency_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submodule_root = _materialized_submodule(tmp_path)
    gitlink = official_mib_source_identity()["mib_fork_commit"]

    def _stdout(repository_root, *args):
        root = Path(repository_root)
        if root == submodule_root:
            return gitlink
        if args == ("rev-parse", "HEAD"):
            return _SOURCE_COMMIT
        if args == ("rev-parse", "HEAD^{tree}"):
            return _SOURCE_TREE
        return (
            "160000 commit "
            f"{gitlink}\tsubmodules/mib-circuit-track"
        )

    def _status(repository_root, *args):
        del args
        return (
            " M MIB_circuit_track/evaluation.py"
            if Path(repository_root) == submodule_root
            else ""
        )

    monkeypatch.setattr(
        "mi.data.mib_localization_identity._git_status",
        _status,
    )
    monkeypatch.setattr(
        "mi.data.mib_localization_identity._git_stdout",
        _stdout,
    )

    with pytest.raises(RuntimeError, match="clean tracked MIB dependency"):
        repository_localization_source_identity(tmp_path)
