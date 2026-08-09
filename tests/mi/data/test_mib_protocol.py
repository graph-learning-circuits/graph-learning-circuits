from __future__ import annotations

from dataclasses import replace

import pytest

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankPool,
    FeatureBankShard,
    MIB_RAW_FEATURE_VERSION,
)
from mi.data.mib_protocol import (
    MIB_CANONICAL_SUPPORT_DEFINITION,
    MIB_EVALUATION_ARTIFACT_SPLIT,
    MIB_EVALUATION_SPLIT,
    MIB_LOCALIZATION_CONTEXT_BUDGET,
    MIB_PRIMARY_METRICS,
    MIB_SECONDARY_METRICS,
    format_mib_query_size,
    mib_metric_roles,
    mib_query_size_metadata_value,
    normalize_mib_query_size,
    validate_canonical_mib_evaluation_splits,
    validate_mib_localization_manifest,
    validate_mib_reported_metrics,
    validate_supervised_mib_evaluation_splits,
)
from mi.data.mib_localization_identity import (
    MIB_LOCALIZATION_IDENTITY_METADATA_FIELD,
    MIB_LOCALIZATION_PREFIX_RULE,
    MIB_LOCALIZATION_PUBLIC_TEST_ORDER,
    MIBLocalizationIdentity,
)
from mi.evaluation.official_mib_api import official_mib_source_identity


def _shard(pool: FeatureBankPool, count: int) -> FeatureBankShard:
    return FeatureBankShard(
        pool=pool,
        relative_path=f"{pool.value}.pt",
        example_count=count,
        tensors=(),
    )


def _localization_manifest(
    *,
    task_id: str = "gpt2_ioi",
    count: int = MIB_LOCALIZATION_CONTEXT_BUDGET,
    public_test_total_count: int | None = None,
) -> FeatureBankCaseManifest:
    total_count = count if public_test_total_count is None else public_test_total_count
    evaluator = official_mib_source_identity()
    identity = MIBLocalizationIdentity(
        task_id=task_id,
        source_commit="a" * 40,
        source_tree="b" * 40,
        mib_gitlink=evaluator["mib_fork_commit"],
        model_id="gpt2-small",
        model_revision="c" * 40,
        tokenizer_id="gpt2",
        tokenizer_revision="d" * 40,
        evaluator_identity=tuple(sorted(evaluator.items())),
        public_test_fingerprint="filtered-public-test-fingerprint",
        public_test_total_count=total_count,
        public_test_order=MIB_LOCALIZATION_PUBLIC_TEST_ORDER,
        prefix_rule=MIB_LOCALIZATION_PREFIX_RULE,
        realized_count=count,
    )
    return FeatureBankCaseManifest(
        benchmark="mib",
        case_id=task_id,
        feature_version=MIB_RAW_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(
            relative_path="graph.pt",
            num_nodes=3,
            num_edges=2,
        ),
        shards=(_shard(FeatureBankPool.TEST_SUPPORT, count),),
        metadata={
            "model_name": task_id.rsplit("_", maxsplit=1)[0],
            "task_name": task_id.rsplit("_", maxsplit=1)[1],
            "localization_split": "test",
            "localization_max_examples": MIB_LOCALIZATION_CONTEXT_BUDGET,
            "localization_examples": count,
            MIB_LOCALIZATION_IDENTITY_METADATA_FIELD: identity.to_metadata(),
        },
    )


def test_native_edge_pruning_constants_remain_separate() -> None:
    assert MIB_CANONICAL_SUPPORT_DEFINITION == (
        "first_min_100_filtered_train_examples"
    )
    assert MIB_EVALUATION_SPLIT == "validation"
    assert MIB_EVALUATION_ARTIFACT_SPLIT == "val"
    assert MIB_PRIMARY_METRICS == ("cpr", "cmd")
    assert MIB_SECONDARY_METRICS == ("cmd_minus_cpr",)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("full", None),
        (" FULL ", None),
        (7, 7),
        ("11", 11),
    ],
)
def test_query_size_normalization(value, expected) -> None:
    assert normalize_mib_query_size(value) == expected
    assert format_mib_query_size(expected) == (
        "full" if expected is None else str(expected)
    )
    assert mib_query_size_metadata_value(expected) == (
        "full" if expected is None else expected
    )


@pytest.mark.parametrize("value", ["", 0, -1, "not-an-integer"])
def test_query_size_normalization_rejects_invalid_values(value) -> None:
    with pytest.raises((TypeError, ValueError)):
        normalize_mib_query_size(value)


def test_localization_manifest_accepts_exact_canonical_public_test_prefix() -> None:
    assert validate_mib_localization_manifest(_localization_manifest()) == 100
    assert validate_mib_localization_manifest(
        _localization_manifest(count=43)
    ) == 43


def test_localization_manifest_rejects_truncated_diagnostic_prefix() -> None:
    manifest = _localization_manifest(count=43)
    metadata = dict(manifest.metadata)
    identity = dict(metadata[MIB_LOCALIZATION_IDENTITY_METADATA_FIELD])
    public_test = dict(identity["public_test"])
    public_test["total_count"] = 100
    identity["public_test"] = public_test
    metadata[MIB_LOCALIZATION_IDENTITY_METADATA_FIELD] = identity
    manifest = replace(manifest, metadata=metadata)

    with pytest.raises(ValueError, match="min\\(100, public_test_total_count\\)"):
        validate_mib_localization_manifest(manifest)


@pytest.mark.parametrize(
    ("field_name", "replacement", "message"),
    [
        ("benchmark", "interpbench", "requires a MIB"),
        ("metadata.localization_split", "train", "localization_split"),
        ("metadata.localization_max_examples", 99, "localization_max_examples"),
        ("metadata.localization_examples", 99, "localization_examples"),
        (
            f"metadata.{MIB_LOCALIZATION_IDENTITY_METADATA_FIELD}",
            None,
            "missing the compact localization identity",
        ),
        ("metadata.model_name", "", "identify its model and task"),
        ("metadata.task_name", "", "identify its model and task"),
    ],
)
def test_localization_manifest_rejects_contract_drift(
    field_name: str,
    replacement: object,
    message: str,
) -> None:
    manifest = _localization_manifest()
    if field_name == "benchmark":
        manifest = replace(manifest, benchmark=str(replacement))
    else:
        metadata = dict(manifest.metadata)
        metadata[field_name.removeprefix("metadata.")] = replacement
        manifest = replace(manifest, metadata=metadata)

    with pytest.raises(ValueError, match=message):
        validate_mib_localization_manifest(manifest)


@pytest.mark.parametrize("count", [0, 101])
def test_localization_manifest_rejects_invalid_context_count(count: int) -> None:
    manifest = _localization_manifest()
    manifest = replace(
        manifest,
        shards=(_shard(FeatureBankPool.TEST_SUPPORT, count),),
    )

    with pytest.raises(ValueError, match="1 to 100"):
        validate_mib_localization_manifest(manifest)


def test_localization_manifest_rejects_extra_pool() -> None:
    manifest = _localization_manifest()
    manifest = replace(
        manifest,
        shards=manifest.shards + (_shard(FeatureBankPool.TEST_QUERY, 1),),
    )

    with pytest.raises(ValueError, match="contain only test_support"):
        validate_mib_localization_manifest(manifest)


@pytest.mark.parametrize("splits", [(), ("val",), ("train",), ("test", "val")])
def test_supervised_split_gate_accepts_only_public_test(splits) -> None:
    with pytest.raises(ValueError, match="exactly --splits=test"):
        validate_supervised_mib_evaluation_splits(splits)

    validate_supervised_mib_evaluation_splits(("test",))


def test_native_edge_pruning_split_gate_remains_validation_only() -> None:
    validate_canonical_mib_evaluation_splits(("val",))
    with pytest.raises(ValueError, match="exactly --splits=val"):
        validate_canonical_mib_evaluation_splits(("test",))


def test_metric_roles_are_task_specific() -> None:
    assert mib_metric_roles("interpbench_ioi") == {
        "primary": ["auroc"],
        "secondary": [],
    }
    assert mib_metric_roles("gpt2_ioi") == {
        "primary": ["cpr", "cmd"],
        "secondary": [],
    }


@pytest.mark.parametrize(
    ("task_id", "metrics"),
    [
        ("interpbench_ioi", {"auroc": 0.8}),
        ("gpt2_ioi", {"cpr": 0.6, "cmd": 0.2}),
    ],
)
def test_reported_metrics_accept_exact_official_families(
    task_id: str,
    metrics: dict[str, float],
) -> None:
    validate_mib_reported_metrics(
        metrics,
        task_id=task_id,
        surface="test",
    )


@pytest.mark.parametrize(
    ("task_id", "metrics"),
    [
        ("gpt2_ioi", {"cpr": float("nan"), "cmd": 0.2}),
        ("gpt2_ioi", {"cpr": 0.6, "cmd": True}),
        ("gpt2_ioi", {"cpr": 0.6}),
        ("gpt2_ioi", {"cpr": 0.6, "cmd": 0.2, "auroc": 0.8}),
        ("interpbench_ioi", {"auroc": 0.8, "cpr": 0.4}),
        ("interpbench_ioi", {"cpr": 0.4, "cmd": 0.2}),
    ],
)
def test_reported_metrics_fail_closed(
    task_id: str,
    metrics: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        validate_mib_reported_metrics(
            metrics,
            task_id=task_id,
            surface="test",
        )


def test_legacy_behavior_summary_checks_cmd_minus_cpr() -> None:
    validate_mib_reported_metrics(
        {"cpr": 0.6, "cmd": 0.2, "cmd_minus_cpr": -0.4},
        surface="native Edge Pruning result",
    )
    with pytest.raises(ValueError, match="must equal CMD minus CPR"):
        validate_mib_reported_metrics(
            {"cpr": 0.6, "cmd": 0.2, "cmd_minus_cpr": 0.4},
            surface="native Edge Pruning result",
        )
