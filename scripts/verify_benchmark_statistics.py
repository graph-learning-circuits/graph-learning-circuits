"""Verify benchmark-statistics artifacts against their schema and contracts before reporting them."""

from __future__ import annotations

import argparse
import textwrap
from collections import Counter
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from mi.data.benchmark_statistics import (
    BENCHMARK_STATISTICS_SCHEMA_VERSION,
    BenchmarkCaseStatistics,
    NumericSummary,
    aggregate_benchmark_statistics,
    benchmark_case_statistics_from_dict,
    default_quick_mib_statistics_task_ids,
    feature_bank_pool_role,
    feature_bank_pool_split,
)
from mi.data.feature_bank import (
    FEATURE_BANK_POOL_ORDER,
    INTERPBENCH_HELDOUT_EVAL_EXAMPLE_COUNT,
)
from mi.data.mib import list_mib_task_ids
from mi.file_io import sha256_file
from mi.graphs.raw_graph_artifact import canonicalize_raw_graph_source_state_kind
from scripts.line_graph.interpbench_case_selection import (
    DEFAULT_INTERPBENCH_EVAL_CONTRACT,
    load_interpbench_eval_contract_specs,
)


EXPECTED_MIB_FULL_CASE_IDS: tuple[str, ...] = (
    "interpbench_ioi",
    "gpt2_ioi",
    "qwen2.5_ioi",
    "qwen2.5_mcqa",
    "gemma2_ioi",
    "gemma2_mcqa",
    "gemma2_arc_easy",
    "llama3_ioi",
    "llama3_mcqa",
    "llama3_arithmetic_addition",
    "llama3_arithmetic_subtraction",
    "llama3_arc_easy",
    "llama3_arc_challenge",
)

EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS: tuple[str, ...] = (
    "3",
    "4",
    "8",
    "11",
    "13",
    "18",
    "19",
    "20",
    "21",
    "26",
    "29",
    "33",
    "34",
    "35",
    "36",
    "37",
)
EXPECTED_INTERPBENCH_PAPER_16_CONTRACT_VERSION = 1
EXPECTED_INTERPBENCH_PAPER_16_CONTRACT_SCOPE = "paper_aligned"
EXPECTED_INTERPBENCH_PAPER_16_CONTRACT_KIND = "explicit_case_ids"
EXPECTED_INTERPBENCH_PAPER_16_SPLIT_ALIAS = "paper_aligned_eval"
EXPECTED_INTERPBENCH_PAPER_16_EVALUATION_STAGE = (
    "interpbench_paper_aligned_eval"
)

DEFAULT_MIB_STATS_FEATURE_BANK_ROOT_NAME = "mib_feature_bank_eval_only_v3"
DEFAULT_INTERPBENCH_STATS_FEATURE_BANK_ROOT_NAME = (
    "raw_feature_bank_interpbench_non_ioi_support8_query1"
)


LOCAL_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]"),
    re.compile(r"\\\\{2,}"),
    re.compile(r"/(?:home|data|tmp|scratch|mnt|work|lustre|gpfs|nfs)/"),
    re.compile(r"file://", re.IGNORECASE),
    re.compile(r"olp_[A-Za-z0-9]+"),
    re.compile(r"(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\b(?:HF_TOKEN|GITHUB_TOKEN|OPENAI_API_KEY)\b"),
    re.compile(r'"artifact_path"\s*:'),
    re.compile(r'"checkout_path"\s*:'),
)

OPERATOR_SHAPE_KEY_PATTERN = re.compile(
    r"^(?P<source_dim>[0-9]+)x(?P<shared_dim>[0-9]+)x"
    r"(?P<dest_dim>[0-9]+):(?P<source_kind>[A-Za-z0-9_]+):"
    r"vocab=(?P<vocab_size>[0-9]+):pos=(?P<position_size>[0-9]+)$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("artifact", type=Path)
    parser.add_argument(
        "--contract",
        choices=["mib_full", "interpbench_paper_16"],
        required=True,
        help="Artifact contract to verify against.",
    )
    parser.add_argument(
        "--shard-root",
        type=Path,
        default=None,
        help="Optional directory containing shard JSON files listed in source metadata.",
    )
    parser.add_argument(
        "--feature-bank-root-name",
        type=str,
        default="",
        help="Expected path-free feature-bank root name recorded in source metadata.",
    )
    return parser.parse_args()


def verify_artifact(
    artifact_path: Path,
    *,
    contract: str,
    shard_root: Path | None = None,
    feature_bank_root_name: str = "",
) -> None:
    payload_text = artifact_path.read_text(encoding="utf-8")
    verify_no_local_leaks(payload_text)
    payload = _as_mapping(json.loads(payload_text), context=str(artifact_path))
    if contract == "mib_full":
        verify_mib_full_statistics_payload(
            payload,
            shard_root=shard_root,
            feature_bank_root_name=(
                feature_bank_root_name or DEFAULT_MIB_STATS_FEATURE_BANK_ROOT_NAME
            ),
        )
        return
    if contract == "interpbench_paper_16":
        verify_interpbench_paper_16_statistics_payload(
            payload,
            shard_root=shard_root,
            feature_bank_root_name=(
                feature_bank_root_name
                or DEFAULT_INTERPBENCH_STATS_FEATURE_BANK_ROOT_NAME
            ),
        )
        return
    raise ValueError(f"Unsupported benchmark-statistics contract {contract!r}.")


def verify_mib_full_statistics_payload(
    payload: Mapping[str, object],
    *,
    shard_root: Path | None = None,
    feature_bank_root_name: str = DEFAULT_MIB_STATS_FEATURE_BANK_ROOT_NAME,
) -> None:
    """Verify the canonical full-MIB benchmark-statistics artifact."""
    _require_schema(payload, context="benchmark statistics payload")
    source = _required_mapping(payload, "source", context="benchmark statistics payload")
    inventory = _required_mapping(
        payload,
        "inventory",
        context="benchmark statistics payload",
    )
    summary = _required_mapping(payload, "summary", context="benchmark statistics payload")
    case_payloads = _required_sequence(
        payload,
        "cases",
        context="benchmark statistics payload",
    )
    rows = [
        benchmark_case_statistics_from_dict(
            _as_mapping(row, context=f"cases[{index}]"),
            context=f"cases[{index}]",
        )
        for index, row in enumerate(case_payloads)
    ]
    expected_case_ids = list(EXPECTED_MIB_FULL_CASE_IDS)
    registry_case_ids = tuple(list_mib_task_ids())
    if registry_case_ids != EXPECTED_MIB_FULL_CASE_IDS:
        raise ValueError(
            "The repo MIB task registry has drifted from the pinned mib_full "
            f"statistics contract; expected {list(EXPECTED_MIB_FULL_CASE_IDS)}, "
            f"got {list(registry_case_ids)}."
        )
    observed_case_ids = sorted(row.case_id for row in rows)
    if observed_case_ids != sorted(expected_case_ids):
        raise ValueError(
            "mib_full statistics must contain exactly the canonical MIB task IDs; "
            f"expected {sorted(expected_case_ids)}, got {observed_case_ids}."
        )
    _verify_mib_full_inventory(inventory, expected_case_ids=expected_case_ids)
    _verify_mib_full_source_metadata(
        source,
        expected_count=len(expected_case_ids),
        expected_case_ids=expected_case_ids,
        feature_bank_root_name=feature_bank_root_name,
    )
    for row in rows:
        _verify_mib_full_row(row)
    _verify_summary(rows, summary)
    if shard_root is not None:
        _verify_shard_artifacts(
            source,
            shard_root=shard_root,
            expected_case_ids=expected_case_ids,
            merged_rows=rows,
        )


def verify_interpbench_paper_16_statistics_payload(
    payload: Mapping[str, object],
    *,
    shard_root: Path | None = None,
    feature_bank_root_name: str = DEFAULT_INTERPBENCH_STATS_FEATURE_BANK_ROOT_NAME,
) -> None:
    """Verify the canonical InterpBench paper-16 benchmark-statistics artifact."""
    _require_schema(payload, context="benchmark statistics payload")
    source = _required_mapping(payload, "source", context="benchmark statistics payload")
    inventory = _required_mapping(
        payload,
        "inventory",
        context="benchmark statistics payload",
    )
    summary = _required_mapping(payload, "summary", context="benchmark statistics payload")
    case_payloads = _required_sequence(
        payload,
        "cases",
        context="benchmark statistics payload",
    )
    rows = [
        benchmark_case_statistics_from_dict(
            _as_mapping(row, context=f"cases[{index}]"),
            context=f"cases[{index}]",
        )
        for index, row in enumerate(case_payloads)
    ]
    _verify_interpbench_paper_16_contract_loader()
    expected_case_ids = list(EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS)
    observed_case_ids = sorted(row.case_id for row in rows)
    if observed_case_ids != sorted(expected_case_ids):
        raise ValueError(
            "interpbench_paper_16 statistics must contain exactly the canonical "
            f"paper-16 case IDs; expected {sorted(expected_case_ids)}, "
            f"got {observed_case_ids}."
        )
    _verify_interpbench_paper_16_inventory(
        inventory,
        expected_case_ids=expected_case_ids,
    )
    _verify_interpbench_paper_16_source_metadata(
        source,
        expected_count=len(expected_case_ids),
        expected_case_ids=expected_case_ids,
        feature_bank_root_name=feature_bank_root_name,
    )
    for row in rows:
        _verify_interpbench_paper_16_row(row)
    _verify_summary(rows, summary)
    if shard_root is not None:
        _verify_interpbench_shard_artifacts(
            source,
            shard_root=shard_root,
            expected_case_ids=expected_case_ids,
            merged_rows=rows,
        )


def _verify_interpbench_paper_16_contract_loader() -> None:
    """Guard the verifier pin against drift in the canonical eval-contract specs."""
    if DEFAULT_INTERPBENCH_EVAL_CONTRACT != "paper_16":
        raise ValueError(
            "The default InterpBench eval-contract constant drifted from the "
            "pinned paper_16 statistics verifier contract."
        )
    specs = load_interpbench_eval_contract_specs()
    _require_equal(
        specs.get("default_contract"),
        "paper_16",
        "interpbench eval-contract specs.default_contract",
    )
    contracts = _required_sequence(
        specs,
        "contracts",
        context="interpbench eval-contract specs",
    )
    paper_16_specs = [
        _as_mapping(contract, context="interpbench eval-contract specs.contracts[]")
        for contract in contracts
        if isinstance(contract, Mapping) and contract.get("name") == "paper_16"
    ]
    if len(paper_16_specs) != 1:
        raise ValueError(
            "The canonical InterpBench eval-contract specs must contain exactly "
            f"one paper_16 contract, got {len(paper_16_specs)}."
        )
    spec = paper_16_specs[0]
    _require_equal(spec.get("benchmark"), "interpbench", "paper_16.benchmark")
    _require_equal(
        spec.get("version"),
        EXPECTED_INTERPBENCH_PAPER_16_CONTRACT_VERSION,
        "paper_16.version",
    )
    _require_equal(
        spec.get("scope"),
        EXPECTED_INTERPBENCH_PAPER_16_CONTRACT_SCOPE,
        "paper_16.scope",
    )
    _require_equal(
        spec.get("kind"),
        EXPECTED_INTERPBENCH_PAPER_16_CONTRACT_KIND,
        "paper_16.kind",
    )
    _require_equal(
        spec.get("split_alias"),
        EXPECTED_INTERPBENCH_PAPER_16_SPLIT_ALIAS,
        "paper_16.split_alias",
    )
    spec_case_ids = [
        str(case_id)
        for case_id in _required_sequence(
            spec,
            "case_ids",
            context="paper_16",
        )
    ]
    expected_case_ids = list(EXPECTED_INTERPBENCH_PAPER_16_CASE_IDS)
    if spec_case_ids != expected_case_ids:
        raise ValueError(
            "The canonical InterpBench paper_16 eval-contract case list has "
            f"drifted from the pinned statistics verifier contract; expected "
            f"{expected_case_ids}, got {spec_case_ids}."
        )


def verify_no_local_leaks(payload_text: str) -> None:
    """Reject machine-local paths, checkout paths, artifact paths, and tokens."""
    for pattern in LOCAL_LEAK_PATTERNS:
        match = pattern.search(payload_text)
        if match is not None:
            raise ValueError(
                "Benchmark-statistics artifact contains local or secret-looking "
                f"text matching {pattern.pattern!r}: {match.group(0)!r}."
            )


def _verify_mib_full_inventory(
    inventory: Mapping[str, object],
    *,
    expected_case_ids: Sequence[str],
) -> None:
    selected_case_ids = _required_mapping(
        inventory,
        "selected_case_ids",
        context="inventory",
    )
    observed_mib_ids = [
        str(case_id)
        for case_id in _required_sequence(
            selected_case_ids,
            "mib",
            context="inventory.selected_case_ids",
        )
    ]
    if sorted(observed_mib_ids) != sorted(expected_case_ids):
        raise ValueError(
            "inventory.selected_case_ids.mib must cover exactly the canonical "
            f"MIB task IDs; expected {sorted(expected_case_ids)}, "
            f"got {sorted(observed_mib_ids)}."
        )
    mib_inventory = _required_mapping(inventory, "mib", context="inventory")
    registry_case_ids = [
        str(case_id)
        for case_id in _required_sequence(
            mib_inventory,
            "registry_case_ids",
            context="inventory.mib",
        )
    ]
    if tuple(registry_case_ids) != EXPECTED_MIB_FULL_CASE_IDS:
        raise ValueError(
            "inventory.mib.registry_case_ids must match the pinned MIB full "
            f"contract; got {registry_case_ids}."
        )
    _require_equal(
        mib_inventory.get("inventory_source"),
        "mi.data.mib.MIB_TASK_CONFIGS",
        "inventory.mib.inventory_source",
    )
    _verify_mib_artifact_coverage(
        _required_mapping(
            mib_inventory,
            "artifact_coverage",
            context="inventory.mib",
        ),
        selected_case_ids=observed_mib_ids,
        expected_case_ids=expected_case_ids,
    )


def _verify_mib_artifact_coverage(
    coverage: Mapping[str, object],
    *,
    selected_case_ids: Sequence[str],
    expected_case_ids: Sequence[str],
) -> None:
    _verify_mib_artifact_coverage_entry(
        _required_mapping(coverage, "quick", context="inventory.mib.artifact_coverage"),
        selected_case_ids=selected_case_ids,
        expected_case_ids=default_quick_mib_statistics_task_ids(),
        context="inventory.mib.artifact_coverage.quick",
    )
    _verify_mib_artifact_coverage_entry(
        _required_mapping(coverage, "full", context="inventory.mib.artifact_coverage"),
        selected_case_ids=selected_case_ids,
        expected_case_ids=expected_case_ids,
        context="inventory.mib.artifact_coverage.full",
    )


def _verify_mib_artifact_coverage_entry(
    coverage: Mapping[str, object],
    *,
    selected_case_ids: Sequence[str],
    expected_case_ids: Sequence[str],
    context: str,
) -> None:
    expected_payload = _expected_case_coverage_payload(
        selected_case_ids,
        expected_case_ids,
    )
    expected = list(expected_payload["expected_case_ids"])
    observed_expected = [
        str(case_id)
        for case_id in _required_sequence(
            coverage,
            "expected_case_ids",
            context=context,
        )
    ]
    if observed_expected != expected:
        raise ValueError(
            f"{context}.expected_case_ids must be {expected}, got {observed_expected}."
        )
    for key in (
        "covered_case_ids",
        "missing_case_ids",
        "unexpected_case_ids",
    ):
        observed_values = [
            str(case_id)
            for case_id in _required_sequence(coverage, key, context=context)
        ]
        expected_values = list(expected_payload[key])
        if observed_values != expected_values:
            raise ValueError(
                f"{context}.{key} must be {expected_values}, got {observed_values}."
            )
    for key in (
        "expected_case_count",
        "selected_case_count",
        "covered_case_count",
        "covers_expected",
        "exact_match",
    ):
        _require_equal(
            coverage.get(key),
            expected_payload[key],
            f"{context}.{key}",
        )


def _verify_interpbench_paper_16_inventory(
    inventory: Mapping[str, object],
    *,
    expected_case_ids: Sequence[str],
) -> None:
    selected_case_ids = _required_mapping(
        inventory,
        "selected_case_ids",
        context="inventory",
    )
    observed_interpbench_ids = [
        str(case_id)
        for case_id in _required_sequence(
            selected_case_ids,
            "interpbench",
            context="inventory.selected_case_ids",
        )
    ]
    if sorted(observed_interpbench_ids) != sorted(expected_case_ids):
        raise ValueError(
            "inventory.selected_case_ids.interpbench must cover exactly the "
            f"canonical paper-16 case IDs; expected {sorted(expected_case_ids)}, "
            f"got {sorted(observed_interpbench_ids)}."
        )
    interpbench_inventory = _required_mapping(
        inventory,
        "interpbench",
        context="inventory",
    )
    _require_equal(
        interpbench_inventory.get("eval_contract"),
        "paper_16",
        "inventory.interpbench.eval_contract",
    )
    _require_equal(
        interpbench_inventory.get("inventory_source"),
        "scripts.line_graph.interpbench_case_selection",
        "inventory.interpbench.inventory_source",
    )
    metadata = _required_mapping(
        interpbench_inventory,
        "eval_contract_metadata",
        context="inventory.interpbench",
    )
    _verify_interpbench_eval_contract_metadata(
        metadata,
        expected_case_ids=expected_case_ids,
        context="inventory.interpbench.eval_contract_metadata",
    )


def _expected_case_coverage_payload(
    selected_case_ids: Sequence[str],
    expected_case_ids: Sequence[str],
) -> dict[str, object]:
    selected = [str(case_id) for case_id in selected_case_ids]
    expected = [str(case_id) for case_id in expected_case_ids]
    selected_set = set(selected)
    expected_set = set(expected)
    covered = [case_id for case_id in expected if case_id in selected_set]
    missing = [case_id for case_id in expected if case_id not in selected_set]
    unexpected = [case_id for case_id in selected if case_id not in expected_set]
    return {
        "expected_case_count": len(expected),
        "selected_case_count": len(selected),
        "covered_case_count": len(covered),
        "expected_case_ids": expected,
        "covered_case_ids": covered,
        "missing_case_ids": missing,
        "unexpected_case_ids": unexpected,
        "covers_expected": not missing,
        "exact_match": not missing and not unexpected,
    }


def _verify_mib_full_source_metadata(
    source: Mapping[str, object],
    *,
    expected_count: int,
    expected_case_ids: Sequence[str],
    feature_bank_root_name: str,
) -> None:
    _require_equal(
        source.get("feature_bank_root_name"),
        feature_bank_root_name,
        "source.feature_bank_root_name",
    )
    if "input_artifact_count" not in source and "input_artifacts" not in source:
        _verify_direct_mib_full_source_metadata(
            source,
            expected_case_ids=expected_case_ids,
        )
        return
    _verify_merged_mib_full_source_metadata(
        source,
        expected_count=expected_count,
    )


def _verify_direct_mib_full_source_metadata(
    source: Mapping[str, object],
    *,
    expected_case_ids: Sequence[str],
) -> None:
    _require_equal(source.get("benchmark"), "mib", "source.benchmark")
    _require_equal(source.get("mib_target_set"), "mib_full", "source.mib_target_set")
    mib_task_ids = [
        str(case_id)
        for case_id in _required_sequence(
            source,
            "mib_task_ids",
            context="source",
        )
    ]
    if sorted(mib_task_ids) != sorted(expected_case_ids):
        raise ValueError(
            "source.mib_task_ids must cover exactly the canonical MIB task IDs; "
            f"expected {sorted(expected_case_ids)}, got {sorted(mib_task_ids)}."
        )


def _verify_merged_mib_full_source_metadata(
    source: Mapping[str, object],
    *,
    expected_count: int,
) -> None:
    _require_equal(
        source.get("input_artifact_count"),
        expected_count,
        "source.input_artifact_count",
    )
    _require_equal(
        source.get("target_set_override"),
        "mib_full",
        "source.target_set_override",
    )
    input_artifacts = _required_sequence(source, "input_artifacts", context="source")
    if len(input_artifacts) != expected_count:
        raise ValueError(
            f"source.input_artifacts must contain {expected_count} entries, "
            f"got {len(input_artifacts)}."
        )
    filenames: set[str] = set()
    indexes: set[int] = set()
    for artifact in input_artifacts:
        entry = _as_mapping(artifact, context="source.input_artifacts[]")
        filename = str(entry.get("filename") or "")
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or filename != Path(filename).name
        ):
            raise ValueError(
                "source.input_artifacts filenames must be basename-only, "
                f"got {filename!r}."
            )
        if filename in filenames:
            raise ValueError(f"Duplicate source input artifact filename {filename!r}.")
        filenames.add(filename)
        index = _required_int(entry, "input_index", context="source.input_artifacts[]")
        if index in indexes:
            raise ValueError(f"Duplicate source input artifact index {index}.")
        indexes.add(index)
        digest = str(entry.get("sha256") or "")
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(
                f"source.input_artifacts sha256 for {filename!r} is not valid."
            )
    if indexes != set(range(expected_count)):
        raise ValueError(
            "source.input_artifacts input_index values must be contiguous from zero."
        )


def _verify_interpbench_paper_16_source_metadata(
    source: Mapping[str, object],
    *,
    expected_count: int,
    expected_case_ids: Sequence[str],
    feature_bank_root_name: str,
) -> None:
    _require_equal(
        source.get("feature_bank_root_name"),
        feature_bank_root_name,
        "source.feature_bank_root_name",
    )
    if "input_artifact_count" not in source and "input_artifacts" not in source:
        _verify_direct_interpbench_paper_16_source_metadata(
            source,
            expected_case_ids=expected_case_ids,
        )
        return
    _verify_merged_interpbench_paper_16_source_metadata(
        source,
        expected_count=expected_count,
        expected_case_ids=expected_case_ids,
    )


def _verify_direct_interpbench_paper_16_source_metadata(
    source: Mapping[str, object],
    *,
    expected_case_ids: Sequence[str],
    selected_case_ids: Sequence[str] | None = None,
) -> None:
    selected_case_ids = (
        list(expected_case_ids)
        if selected_case_ids is None
        else [str(case_id) for case_id in selected_case_ids]
    )
    _require_equal(source.get("benchmark"), "interpbench", "source.benchmark")
    _require_equal(
        source.get("interpbench_eval_contract"),
        "paper_16",
        "source.interpbench_eval_contract",
    )
    case_ids = [
        str(case_id)
        for case_id in _required_sequence(
            source,
            "interpbench_case_ids",
            context="source",
        )
    ]
    if sorted(case_ids) != sorted(selected_case_ids):
        raise ValueError(
            "source.interpbench_case_ids must cover exactly the canonical "
            f"paper-16 selected case IDs; expected {sorted(selected_case_ids)}, "
            f"got {sorted(case_ids)}."
        )
    metadata = _required_mapping(
        source,
        "interpbench_eval_contract_metadata",
        context="source",
    )
    _verify_interpbench_eval_contract_metadata(
        metadata,
        expected_case_ids=expected_case_ids,
        selected_case_ids=selected_case_ids,
        context="source.interpbench_eval_contract_metadata",
    )


def _verify_merged_interpbench_paper_16_source_metadata(
    source: Mapping[str, object],
    *,
    expected_count: int,
    expected_case_ids: Sequence[str],
) -> None:
    _verify_direct_interpbench_paper_16_source_metadata(
        source,
        expected_case_ids=expected_case_ids,
    )
    _require_equal(
        source.get("input_artifact_count"),
        expected_count,
        "source.input_artifact_count",
    )
    _require_equal(
        source.get("target_set_override"),
        "paper_16",
        "source.target_set_override",
    )
    input_artifacts = _required_sequence(source, "input_artifacts", context="source")
    if len(input_artifacts) != expected_count:
        raise ValueError(
            f"source.input_artifacts must contain {expected_count} entries, "
            f"got {len(input_artifacts)}."
        )
    filenames: set[str] = set()
    indexes: set[int] = set()
    for artifact in input_artifacts:
        entry = _as_mapping(artifact, context="source.input_artifacts[]")
        filename = str(entry.get("filename") or "")
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or filename != Path(filename).name
        ):
            raise ValueError(
                "source.input_artifacts filenames must be basename-only, "
                f"got {filename!r}."
            )
        if filename in filenames:
            raise ValueError(f"Duplicate source input artifact filename {filename!r}.")
        filenames.add(filename)
        index = _required_int(entry, "input_index", context="source.input_artifacts[]")
        if index in indexes:
            raise ValueError(f"Duplicate source input artifact index {index}.")
        indexes.add(index)
        digest = str(entry.get("sha256") or "")
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(
                f"source.input_artifacts sha256 for {filename!r} is not valid."
            )
    if indexes != set(range(expected_count)):
        raise ValueError(
            "source.input_artifacts input_index values must be contiguous from zero."
        )


def _verify_interpbench_eval_contract_metadata(
    metadata: Mapping[str, object],
    *,
    expected_case_ids: Sequence[str],
    selected_case_ids: Sequence[str] | None = None,
    context: str,
) -> None:
    expected_case_ids = [str(case_id) for case_id in expected_case_ids]
    selected_case_ids = (
        list(expected_case_ids)
        if selected_case_ids is None
        else [str(case_id) for case_id in selected_case_ids]
    )
    is_full_benchmark = selected_case_ids == expected_case_ids
    expected_scope = "benchmark" if is_full_benchmark else "partial_non_benchmark"
    _require_equal(
        metadata.get("evaluation_stage"),
        EXPECTED_INTERPBENCH_PAPER_16_EVALUATION_STAGE,
        f"{context}.evaluation_stage",
    )
    split_aliases = _required_mapping(metadata, "split_aliases", context=context)
    _require_equal(
        split_aliases.get("test"),
        EXPECTED_INTERPBENCH_PAPER_16_SPLIT_ALIAS,
        f"{context}.split_aliases.test",
    )
    _require_equal(
        metadata.get("support_set_scope"),
        "sampled_examples",
        f"{context}.support_set_scope",
    )
    _require_equal(
        metadata.get("support_example_count"),
        INTERPBENCH_HELDOUT_EVAL_EXAMPLE_COUNT,
        f"{context}.support_example_count",
    )
    _require_equal(
        metadata.get("support_chunking_semantics"),
        "sampled_chunked_materialization",
        f"{context}.support_chunking_semantics",
    )
    _require_equal(
        metadata.get("benchmark_scope"),
        expected_scope,
        f"{context}.benchmark_scope",
    )
    _require_equal(
        metadata.get("is_full_benchmark_eval"),
        is_full_benchmark,
        f"{context}.is_full_benchmark_eval",
    )
    _require_equal(
        metadata.get("is_partial_non_benchmark"),
        not is_full_benchmark,
        f"{context}.is_partial_non_benchmark",
    )
    if not isinstance(metadata.get("availability_dependent"), bool):
        raise ValueError(f"{context}.availability_dependent must be a boolean.")
    _require_equal(
        metadata.get("interpbench_eval_contract_name"),
        "paper_16",
        f"{context}.interpbench_eval_contract_name",
    )
    _require_equal(
        metadata.get("interpbench_eval_contract_version"),
        EXPECTED_INTERPBENCH_PAPER_16_CONTRACT_VERSION,
        f"{context}.interpbench_eval_contract_version",
    )
    _require_equal(
        metadata.get("interpbench_eval_contract_scope"),
        EXPECTED_INTERPBENCH_PAPER_16_CONTRACT_SCOPE,
        f"{context}.interpbench_eval_contract_scope",
    )
    _require_equal(
        metadata.get("interpbench_eval_contract_kind"),
        EXPECTED_INTERPBENCH_PAPER_16_CONTRACT_KIND,
        f"{context}.interpbench_eval_contract_kind",
    )
    expected_case_id_fields = {
        "benchmark_case_ids": expected_case_ids,
        "requested_case_ids": selected_case_ids,
        "interpbench_eval_contract_case_ids": expected_case_ids,
        "interpbench_structural_holdout_case_ids": expected_case_ids,
    }
    for key, expected in expected_case_id_fields.items():
        observed = [
            str(case_id)
            for case_id in _required_sequence(metadata, key, context=context)
        ]
        if observed != expected:
            raise ValueError(
                f"{context}.{key} must match the canonical paper-16 "
                f"contract order; expected {expected}, got {observed}."
            )

def _verify_mib_full_row(row: BenchmarkCaseStatistics) -> None:
    if row.benchmark != "mib":
        raise ValueError(f"mib_full row {row.case_id!r} has benchmark {row.benchmark!r}.")
    if row.target_set != "mib_full":
        raise ValueError(
            f"mib_full row {row.case_id!r} has target_set {row.target_set!r}."
        )
    _verify_mib_case_metadata(row)
    if row.raw_circuit.node_count <= 0 or row.raw_circuit.edge_count <= 0:
        raise ValueError(f"mib_full row {row.case_id!r} has an empty raw circuit.")
    _verify_raw_circuit_statistics(row)
    if row.feature_bank is None:
        raise ValueError(
            f"mib_full row {row.case_id!r} is missing feature-bank source metadata."
        )
    _verify_feature_bank_metadata(row)
    _verify_split_inventory(row)
    _require_relative_feature_path(
        row.feature_bank.manifest_path,
        expected=f"mib/{row.case_id}/manifest.json",
        context=f"{row.case_id}.feature_bank.manifest_path",
    )
    _require_relative_feature_path(
        row.feature_bank.graph_path,
        expected=f"mib/{row.case_id}/graph.pt",
        context=f"{row.case_id}.feature_bank.graph_path",
    )
    if row.case_id == "interpbench_ioi":
        _verify_mib_interpbench_ioi_ground_truth(row)
        return
    _verify_mib_behavior_only_ground_truth(row)
    if row.model.parameter_count is None or row.model.parameter_count <= 0:
        raise ValueError(f"Natural MIB row {row.case_id!r} is missing parameter_count.")
    for field_name in ("n_layers", "n_heads", "d_model", "d_mlp", "n_ctx", "d_vocab"):
        value = getattr(row.model, field_name)
        if value is None or value <= 0:
            raise ValueError(f"Natural MIB row {row.case_id!r} is missing {field_name}.")
    for field_name in (
        "parameter_count",
        "n_layers",
        "n_heads",
        "d_model",
        "d_mlp",
        "n_ctx",
        "d_vocab",
    ):
        source = row.model.field_sources.get(field_name, "")
        if not source or source == "unknown":
            raise ValueError(
                f"Natural MIB row {row.case_id!r} is missing provenance for "
                f"model field {field_name}."
            )


def _verify_interpbench_paper_16_row(row: BenchmarkCaseStatistics) -> None:
    if row.benchmark != "interpbench":
        raise ValueError(
            f"interpbench_paper_16 row {row.case_id!r} has benchmark "
            f"{row.benchmark!r}."
        )
    if row.target_set != "paper_16":
        raise ValueError(
            f"interpbench_paper_16 row {row.case_id!r} has target_set "
            f"{row.target_set!r}."
        )
    _verify_interpbench_case_metadata(row)
    if row.raw_circuit.node_count <= 0 or row.raw_circuit.edge_count <= 0:
        raise ValueError(
            f"interpbench_paper_16 row {row.case_id!r} has an empty raw circuit."
        )
    _verify_raw_circuit_statistics(row)
    if row.feature_bank is None:
        raise ValueError(
            f"interpbench_paper_16 row {row.case_id!r} is missing feature-bank "
            "source metadata."
        )
    _verify_feature_bank_metadata(row)
    _verify_split_inventory(row)
    _require_relative_feature_path(
        row.feature_bank.manifest_path,
        expected=f"interpbench/{row.case_id}/manifest.json",
        context=f"{row.case_id}.feature_bank.manifest_path",
    )
    _require_relative_feature_path(
        row.feature_bank.graph_path,
        expected=f"interpbench/{row.case_id}/graph.pt",
        context=f"{row.case_id}.feature_bank.graph_path",
    )
    _verify_interpbench_model_metadata(row)
    _verify_interpbench_ground_truth(row)


def _verify_mib_case_metadata(row: BenchmarkCaseStatistics) -> None:
    model_name, task_name = row.case_id.split("_", maxsplit=1)
    metadata = row.case_metadata
    _require_equal(
        metadata.case_id,
        row.case_id,
        f"{row.case_id}.case_metadata.case_id",
    )
    _require_equal(
        metadata.case_name,
        row.case_id,
        f"{row.case_id}.case_metadata.case_name",
    )
    _require_equal(
        metadata.model_name,
        model_name,
        f"{row.case_id}.case_metadata.model_name",
    )
    _require_equal(
        metadata.task_name,
        task_name,
        f"{row.case_id}.case_metadata.task_name",
    )
    expected_metric = (
        "mib_auroc"
        if row.case_id == "interpbench_ioi"
        else "cmd_cpr"
    )
    _require_equal(
        metadata.metric_name,
        expected_metric,
        f"{row.case_id}.case_metadata.metric_name",
    )


def _verify_interpbench_case_metadata(row: BenchmarkCaseStatistics) -> None:
    metadata = row.case_metadata
    _require_equal(
        metadata.case_id,
        row.case_id,
        f"{row.case_id}.case_metadata.case_id",
    )
    if not metadata.case_name.strip():
        raise ValueError(
            f"interpbench_paper_16 row {row.case_id!r} is missing case_name."
        )
    if not metadata.metric_name.strip():
        raise ValueError(
            f"interpbench_paper_16 row {row.case_id!r} is missing metric_name."
        )


def _verify_interpbench_model_metadata(row: BenchmarkCaseStatistics) -> None:
    if not row.model.model_id.strip():
        raise ValueError(
            f"interpbench_paper_16 row {row.case_id!r} is missing model_id."
        )
    for field_name in ("n_layers", "n_heads", "d_model"):
        value = getattr(row.model, field_name)
        if value is None or value <= 0:
            raise ValueError(
                f"InterpBench row {row.case_id!r} is missing {field_name}."
            )
        source = row.model.field_sources.get(field_name, "")
        if not source or source == "unknown":
            raise ValueError(
                f"InterpBench row {row.case_id!r} is missing provenance for "
                f"model field {field_name}."
            )
    for field_name in ("parameter_count", "d_mlp", "n_ctx", "d_vocab"):
        source = row.model.field_sources.get(field_name, "")
        value = getattr(row.model, field_name)
        if value is not None and value <= 0:
            raise ValueError(
                f"InterpBench row {row.case_id!r} has non-positive {field_name}."
            )
        if value is not None and (not source or source == "unknown"):
            raise ValueError(
                f"InterpBench row {row.case_id!r} is missing provenance for "
                f"model field {field_name}."
            )


def _verify_interpbench_ground_truth(row: BenchmarkCaseStatistics) -> None:
    ground_truth = row.ground_truth
    if not ground_truth.has_ground_truth:
        raise ValueError(
            f"interpbench_paper_16 row {row.case_id!r} must be ground-truth-labeled."
        )
    _require_equal(
        ground_truth.mask_contract,
        "serialized_mask",
        f"{row.case_id}.ground_truth.mask_contract",
    )
    _require_equal(
        ground_truth.mask_shape,
        (row.raw_circuit.edge_count,),
        f"{row.case_id}.ground_truth.mask_shape",
    )
    if ground_truth.edge_count <= 0 or ground_truth.node_count <= 0:
        raise ValueError(
            f"interpbench_paper_16 row {row.case_id!r} has empty ground truth."
        )
    _require_float_close(
        ground_truth.edge_fraction,
        ground_truth.edge_count / row.raw_circuit.edge_count,
        f"{row.case_id}.ground_truth.edge_fraction",
    )
    _require_float_close(
        ground_truth.node_fraction,
        ground_truth.node_count / row.raw_circuit.node_count,
        f"{row.case_id}.ground_truth.node_fraction",
    )
    _require_equal(
        ground_truth.provenance,
        "interpbench_edges_pkl",
        f"{row.case_id}.ground_truth.provenance",
    )
    _require_equal(
        ground_truth.format,
        "autocircuit_edge_mask",
        f"{row.case_id}.ground_truth.format",
    )
    _require_equal(
        ground_truth.reference,
        "staged InterpBench edges.pkl",
        f"{row.case_id}.ground_truth.reference",
    )
    _require_equal(
        ground_truth.evaluation,
        "auroc",
        f"{row.case_id}.ground_truth.evaluation",
    )
    _verify_ground_truth_subgraph_statistics(row)


def _verify_mib_interpbench_ioi_ground_truth(row: BenchmarkCaseStatistics) -> None:
    ground_truth = row.ground_truth
    if not ground_truth.has_ground_truth:
        raise ValueError("mib/interpbench_ioi must be ground-truth-labeled.")
    _require_equal(
        ground_truth.mask_contract,
        "serialized_mask",
        "interpbench_ioi.ground_truth.mask_contract",
    )
    _require_equal(
        ground_truth.mask_shape,
        (row.raw_circuit.edge_count,),
        "interpbench_ioi.ground_truth.mask_shape",
    )
    _require_equal(ground_truth.edge_count, 7, "interpbench_ioi.ground_truth.edge_count")
    _require_equal(ground_truth.node_count, 10, "interpbench_ioi.ground_truth.node_count")
    _require_float_close(
        ground_truth.edge_fraction,
        ground_truth.edge_count / row.raw_circuit.edge_count,
        "interpbench_ioi.ground_truth.edge_fraction",
    )
    _require_float_close(
        ground_truth.node_fraction,
        ground_truth.node_count / row.raw_circuit.node_count,
        "interpbench_ioi.ground_truth.node_fraction",
    )
    _require_equal(
        ground_truth.provenance,
        "mib_hf_interpbench_graph_json",
        "interpbench_ioi.ground_truth.provenance",
    )
    _require_equal(
        ground_truth.format,
        "autocircuit_edge_mask_mapped_from_mib_eap_graph",
        "interpbench_ioi.ground_truth.format",
    )
    _require_equal(
        ground_truth.reference,
        "hf://mib-bench/interpbench/interpbench_graph.json",
        "interpbench_ioi.ground_truth.reference",
    )
    _require_equal(
        ground_truth.evaluation,
        "mib_auroc",
        "interpbench_ioi.ground_truth.evaluation",
    )
    _verify_ground_truth_subgraph_statistics(row)


def _verify_mib_behavior_only_ground_truth(row: BenchmarkCaseStatistics) -> None:
    ground_truth = row.ground_truth
    if ground_truth.has_ground_truth:
        raise ValueError(f"MIB row {row.case_id!r} must be behavior-only.")
    _require_equal(
        ground_truth.mask_contract,
        "behavior_only",
        f"{row.case_id}.ground_truth.mask_contract",
    )
    _require_equal(
        ground_truth.mask_shape,
        (),
        f"{row.case_id}.ground_truth.mask_shape",
    )
    _require_equal(ground_truth.edge_count, 0, f"{row.case_id}.ground_truth.edge_count")
    _require_equal(ground_truth.node_count, 0, f"{row.case_id}.ground_truth.node_count")
    _require_float_close(
        ground_truth.edge_fraction,
        0.0,
        f"{row.case_id}.ground_truth.edge_fraction",
    )
    _require_float_close(
        ground_truth.node_fraction,
        0.0,
        f"{row.case_id}.ground_truth.node_fraction",
    )
    _require_equal(
        ground_truth.provenance,
        "none_behavior_only",
        f"{row.case_id}.ground_truth.provenance",
    )
    _require_equal(ground_truth.format, "none", f"{row.case_id}.ground_truth.format")
    _require_equal(ground_truth.reference, "", f"{row.case_id}.ground_truth.reference")
    _require_equal(
        ground_truth.evaluation,
        "cmd_cpr",
        f"{row.case_id}.ground_truth.evaluation",
    )
    _verify_empty_ground_truth_subgraph_statistics(row)


def _verify_ground_truth_subgraph_statistics(row: BenchmarkCaseStatistics) -> None:
    ground_truth = row.ground_truth
    _require_ground_truth_count_mapping_total(
        ground_truth.node_type_counts,
        expected_total=ground_truth.node_count,
        field_name="node_type_counts",
        row=row,
    )
    _require_ground_truth_count_mapping_total(
        ground_truth.edge_type_counts,
        expected_total=ground_truth.edge_count,
        field_name="edge_type_counts",
        row=row,
    )
    _require_ground_truth_count_mapping_total(
        ground_truth.operator_shape_counts,
        expected_total=ground_truth.edge_count,
        field_name="operator_shape_counts",
        row=row,
    )
    _require_ground_truth_count_mapping_total(
        ground_truth.source_state_kind_counts,
        expected_total=ground_truth.edge_count,
        field_name="source_state_kind_counts",
        row=row,
    )
    max_edges = ground_truth.node_count * max(ground_truth.node_count - 1, 0)
    expected_density = (
        0.0
        if max_edges == 0
        else (ground_truth.edge_count - ground_truth.self_loop_count) / max_edges
    )
    _require_float_close(
        ground_truth.density_directed_no_self,
        expected_density,
        f"{row.case_id}.ground_truth.density_directed_no_self",
    )
    if ground_truth.self_loop_count < 0:
        raise ValueError(
            f"mib_full row {row.case_id!r} has a negative "
            "ground_truth.self_loop_count."
        )
    if ground_truth.self_loop_count > ground_truth.edge_count:
        raise ValueError(
            f"mib_full row {row.case_id!r} ground_truth.self_loop_count "
            "exceeds ground_truth.edge_count."
        )
    _require_equal(
        ground_truth.in_degree.count,
        ground_truth.node_count,
        f"{row.case_id}.ground_truth.in_degree.count",
    )
    _require_equal(
        ground_truth.out_degree.count,
        ground_truth.node_count,
        f"{row.case_id}.ground_truth.out_degree.count",
    )
    _require_summary_mean_total(
        ground_truth.in_degree,
        expected_total=ground_truth.edge_count,
        field_name="ground_truth.in_degree",
        row=row,
    )
    _require_summary_mean_total(
        ground_truth.out_degree,
        expected_total=ground_truth.edge_count,
        field_name="ground_truth.out_degree",
        row=row,
    )
    if ground_truth.weakly_connected_component_count <= 0:
        raise ValueError(
            f"mib_full row {row.case_id!r} ground_truth has no connected components."
        )
    if (
        ground_truth.largest_weakly_connected_component_node_count
        > ground_truth.node_count
    ):
        raise ValueError(
            f"mib_full row {row.case_id!r} ground_truth largest component "
            "exceeds ground_truth.node_count."
        )
    if (
        ground_truth.largest_weakly_connected_component_edge_count
        > ground_truth.edge_count
    ):
        raise ValueError(
            f"mib_full row {row.case_id!r} ground_truth largest component "
            "exceeds ground_truth.edge_count."
        )
    _verify_line_graph_statistics(
        ground_truth.line_graph,
        expected_node_count=ground_truth.edge_count,
        field_name="ground_truth.line_graph",
        row=row,
    )
    _verify_layer_module_head_statistics(
        ground_truth.layer_module_head,
        expected_node_count=ground_truth.node_count,
        field_name="ground_truth.layer_module_head",
        row=row,
    )


def _verify_empty_ground_truth_subgraph_statistics(row: BenchmarkCaseStatistics) -> None:
    ground_truth = row.ground_truth
    if ground_truth.density_directed_no_self != 0.0:
        raise ValueError(
            f"mib_full row {row.case_id!r} behavior-only ground_truth density "
            "must be zero."
        )
    if ground_truth.self_loop_count != 0:
        raise ValueError(
            f"mib_full row {row.case_id!r} behavior-only ground_truth self loops "
            "must be zero."
        )
    if ground_truth.in_degree.count != 0 or ground_truth.out_degree.count != 0:
        raise ValueError(
            f"mib_full row {row.case_id!r} behavior-only ground_truth degree "
            "summaries must be empty."
        )
    if (
        ground_truth.node_type_counts
        or ground_truth.edge_type_counts
        or ground_truth.operator_shape_counts
        or ground_truth.source_state_kind_counts
    ):
        raise ValueError(
            f"mib_full row {row.case_id!r} behavior-only ground_truth count "
            "mappings must be empty."
        )
    if (
        ground_truth.weakly_connected_component_count != 0
        or ground_truth.largest_weakly_connected_component_node_count != 0
        or ground_truth.largest_weakly_connected_component_edge_count != 0
    ):
        raise ValueError(
            f"mib_full row {row.case_id!r} behavior-only ground_truth component "
            "summaries must be empty."
        )
    if (
        ground_truth.line_graph.node_count != 0
        or ground_truth.line_graph.edge_count != 0
        or ground_truth.layer_module_head.layer_counts
        or ground_truth.layer_module_head.module_type_counts
        or ground_truth.layer_module_head.head_counts
    ):
        raise ValueError(
            f"mib_full row {row.case_id!r} behavior-only ground_truth line-graph "
            "and layer/module/head summaries must be empty."
        )


def _require_ground_truth_count_mapping_total(
    counts: Mapping[str, int],
    *,
    expected_total: int,
    field_name: str,
    row: BenchmarkCaseStatistics,
) -> None:
    total = 0
    for key, count in counts.items():
        if not key.strip():
            raise ValueError(
                f"mib_full row {row.case_id!r} has an empty "
                f"ground_truth.{field_name} key."
            )
        if count <= 0:
            raise ValueError(
                f"mib_full row {row.case_id!r} has non-positive "
                f"ground_truth.{field_name} count for {key!r}."
            )
        total += int(count)
    if total != expected_total:
        raise ValueError(
            f"mib_full row {row.case_id!r} ground_truth.{field_name} total "
            "does not match the corresponding ground_truth count."
        )


def _verify_shard_artifacts(
    source: Mapping[str, object],
    *,
    shard_root: Path,
    expected_case_ids: Sequence[str],
    merged_rows: Sequence[BenchmarkCaseStatistics],
) -> None:
    input_artifacts = _required_sequence(source, "input_artifacts", context="source")
    observed_case_ids: set[str] = set()
    merged_rows_by_case = {row.case_id: row for row in merged_rows}
    for artifact in input_artifacts:
        entry = _as_mapping(artifact, context="source.input_artifacts[]")
        filename = str(entry.get("filename") or "")
        shard_path = shard_root / filename
        if not shard_path.is_file():
            raise ValueError(f"Expected shard artifact {filename!r} under {shard_root}.")
        expected_sha256 = str(entry.get("sha256") or "")
        observed_sha256 = sha256_file(shard_path)
        if observed_sha256 != expected_sha256:
            raise ValueError(
                f"Shard artifact {filename!r} has sha256 {observed_sha256}, "
                f"expected {expected_sha256}."
            )
        shard_text = shard_path.read_text(encoding="utf-8")
        verify_no_local_leaks(shard_text)
        shard_payload = _as_mapping(json.loads(shard_text), context=str(shard_path))
        _require_schema(shard_payload, context=f"shard {filename}")
        shard_cases = _required_sequence(
            shard_payload,
            "cases",
            context=f"shard {filename}",
        )
        if len(shard_cases) != 1:
            raise ValueError(f"Shard {filename!r} must contain exactly one case.")
        shard_row = benchmark_case_statistics_from_dict(
            _as_mapping(shard_cases[0], context=f"shard {filename}.cases[0]"),
            context=f"shard {filename}.cases[0]",
        )
        if shard_row.benchmark != "mib":
            raise ValueError(f"Shard {filename!r} has benchmark {shard_row.benchmark!r}.")
        if shard_row.target_set != "explicit_mib":
            raise ValueError(f"Shard {filename!r} has target_set {shard_row.target_set!r}.")
        shard_source = _required_mapping(
            shard_payload,
            "source",
            context=f"shard {filename}",
        )
        _require_equal(
            shard_source.get("mib_target_set"),
            "explicit_mib",
            f"shard {filename}.source.mib_target_set",
        )
        task_ids = _required_sequence(
            shard_source,
            "mib_task_ids",
            context=f"shard {filename}.source",
        )
        if [str(task_id) for task_id in task_ids] != [shard_row.case_id]:
            raise ValueError(
                f"Shard {filename!r} source.mib_task_ids must match its only case."
            )
        merged_row = merged_rows_by_case.get(shard_row.case_id)
        if merged_row is None:
            raise ValueError(
                f"Shard {filename!r} case {shard_row.case_id!r} is missing from "
                "the merged artifact."
            )
        expected_merged_row = replace(shard_row, target_set="mib_full")
        if merged_row.to_dict() != expected_merged_row.to_dict():
            raise ValueError(
                f"Merged row for {shard_row.case_id!r} does not match its shard "
                "row after applying target_set='mib_full'."
            )
        observed_case_ids.add(shard_row.case_id)
    if observed_case_ids != set(expected_case_ids):
        raise ValueError(
            "Shard artifacts must cover exactly the canonical MIB task IDs; "
            f"expected {sorted(expected_case_ids)}, got {sorted(observed_case_ids)}."
        )


def _verify_interpbench_shard_artifacts(
    source: Mapping[str, object],
    *,
    shard_root: Path,
    expected_case_ids: Sequence[str],
    merged_rows: Sequence[BenchmarkCaseStatistics],
) -> None:
    input_artifacts = _required_sequence(source, "input_artifacts", context="source")
    observed_case_ids: set[str] = set()
    merged_rows_by_case = {row.case_id: row for row in merged_rows}
    for artifact in input_artifacts:
        entry = _as_mapping(artifact, context="source.input_artifacts[]")
        filename = str(entry.get("filename") or "")
        shard_path = shard_root / filename
        if not shard_path.is_file():
            raise ValueError(f"Expected shard artifact {filename!r} under {shard_root}.")
        expected_sha256 = str(entry.get("sha256") or "")
        observed_sha256 = sha256_file(shard_path)
        if observed_sha256 != expected_sha256:
            raise ValueError(
                f"Shard artifact {filename!r} has sha256 {observed_sha256}, "
                f"expected {expected_sha256}."
            )
        shard_text = shard_path.read_text(encoding="utf-8")
        verify_no_local_leaks(shard_text)
        shard_payload = _as_mapping(json.loads(shard_text), context=str(shard_path))
        _require_schema(shard_payload, context=f"shard {filename}")
        shard_cases = _required_sequence(
            shard_payload,
            "cases",
            context=f"shard {filename}",
        )
        if len(shard_cases) != 1:
            raise ValueError(f"Shard {filename!r} must contain exactly one case.")
        shard_row = benchmark_case_statistics_from_dict(
            _as_mapping(shard_cases[0], context=f"shard {filename}.cases[0]"),
            context=f"shard {filename}.cases[0]",
        )
        if shard_row.benchmark != "interpbench":
            raise ValueError(
                f"Shard {filename!r} has benchmark {shard_row.benchmark!r}."
            )
        if shard_row.target_set != "paper_16":
            raise ValueError(
                f"Shard {filename!r} has target_set {shard_row.target_set!r}."
            )
        shard_source = _required_mapping(
            shard_payload,
            "source",
            context=f"shard {filename}",
        )
        _require_equal(
            shard_source.get("interpbench_eval_contract"),
            "paper_16",
            f"shard {filename}.source.interpbench_eval_contract",
        )
        case_ids = _required_sequence(
            shard_source,
            "interpbench_case_ids",
            context=f"shard {filename}.source",
        )
        if [str(case_id) for case_id in case_ids] != [shard_row.case_id]:
            raise ValueError(
                f"Shard {filename!r} source.interpbench_case_ids must match "
                "its only case."
            )
        _verify_direct_interpbench_paper_16_source_metadata(
            shard_source,
            expected_case_ids=expected_case_ids,
            selected_case_ids=[shard_row.case_id],
        )
        merged_row = merged_rows_by_case.get(shard_row.case_id)
        if merged_row is None:
            raise ValueError(
                f"Shard {filename!r} case {shard_row.case_id!r} is missing from "
                "the merged artifact."
            )
        if merged_row.to_dict() != shard_row.to_dict():
            raise ValueError(
                f"Merged row for {shard_row.case_id!r} does not match its shard row."
            )
        observed_case_ids.add(shard_row.case_id)
    if observed_case_ids != set(expected_case_ids):
        raise ValueError(
            "Shard artifacts must cover exactly the canonical paper-16 case IDs; "
            f"expected {sorted(expected_case_ids)}, got {sorted(observed_case_ids)}."
        )


def _verify_summary(
    rows: Sequence[BenchmarkCaseStatistics],
    summary: Mapping[str, object],
) -> None:
    expected_summary = aggregate_benchmark_statistics(rows)
    if dict(summary) != expected_summary:
        raise ValueError(
            "summary must match aggregate_benchmark_statistics recomputed from "
            "the verified case rows."
        )


def _verify_feature_bank_metadata(row: BenchmarkCaseStatistics) -> None:
    feature_bank = row.feature_bank
    if feature_bank is None:
        raise ValueError(f"mib_full row {row.case_id!r} is missing feature-bank metadata.")
    if not feature_bank.feature_version.strip():
        raise ValueError(f"mib_full row {row.case_id!r} has an empty feature_version.")
    for field_name in ("manifest_sha256", "graph_sha256"):
        digest = getattr(feature_bank, field_name)
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(
                f"mib_full row {row.case_id!r} has invalid feature_bank.{field_name}."
            )
    if feature_bank.graph_hash is not None and not feature_bank.graph_hash.strip():
        raise ValueError(f"mib_full row {row.case_id!r} has an empty graph_hash.")
    if feature_bank.shard_count <= 0:
        raise ValueError(f"mib_full row {row.case_id!r} has no feature-bank shards.")
    if not feature_bank.shard_pools:
        raise ValueError(f"mib_full row {row.case_id!r} has no shard_pools.")
    if len(set(feature_bank.shard_pools)) != len(feature_bank.shard_pools):
        raise ValueError(f"mib_full row {row.case_id!r} has duplicate shard_pools.")
    if feature_bank.shard_count != len(feature_bank.shard_pools):
        raise ValueError(
            f"mib_full row {row.case_id!r} shard_count does not match shard_pools."
        )
    if any(not str(pool).strip() for pool in feature_bank.shard_pools):
        raise ValueError(f"mib_full row {row.case_id!r} has an empty shard pool name.")


def _verify_split_inventory(row: BenchmarkCaseStatistics) -> None:
    split_inventory = row.split_inventory
    feature_bank = row.feature_bank
    if feature_bank is None:
        raise ValueError(f"mib_full row {row.case_id!r} is missing feature-bank metadata.")
    if not split_inventory.available_pools:
        raise ValueError(f"mib_full row {row.case_id!r} has no split inventory pools.")
    if len(set(split_inventory.available_pools)) != len(split_inventory.available_pools):
        raise ValueError(f"mib_full row {row.case_id!r} has duplicate split inventory pools.")
    if set(split_inventory.available_pools) != set(feature_bank.shard_pools):
        raise ValueError(
            f"mib_full row {row.case_id!r} split inventory pools do not match "
            "feature-bank shard pools."
        )
    if set(split_inventory.pool_example_counts) != set(split_inventory.available_pools):
        raise ValueError(
            f"mib_full row {row.case_id!r} pool example counts do not match "
            "available pools."
        )
    if set(split_inventory.pool_tensor_counts) != set(split_inventory.available_pools):
        raise ValueError(
            f"mib_full row {row.case_id!r} pool tensor counts do not match "
            "available pools."
        )
    for pool in split_inventory.available_pools:
        count = split_inventory.pool_example_counts.get(pool)
        if count is None or count <= 0:
            raise ValueError(
                f"mib_full row {row.case_id!r} pool {pool!r} is missing a "
                "positive example count."
            )
    if not split_inventory.split_pool_counts:
        raise ValueError(f"mib_full row {row.case_id!r} is missing split counts.")
    if not split_inventory.role_pool_counts:
        raise ValueError(f"mib_full row {row.case_id!r} is missing pool role counts.")
    expected_missing_pools = tuple(
        pool.value
        for pool in FEATURE_BANK_POOL_ORDER
        if pool.value not in set(split_inventory.available_pools)
    )
    if split_inventory.missing_standard_pools != expected_missing_pools:
        raise ValueError(
            f"mib_full row {row.case_id!r} missing standard pools do not match "
            "available pools."
        )
    expected_split_counts, expected_split_rows = _expected_pool_group_counts(
        split_inventory.pool_example_counts,
        grouping="split",
    )
    expected_role_counts, expected_role_rows = _expected_pool_group_counts(
        split_inventory.pool_example_counts,
        grouping="role",
    )
    if split_inventory.split_pool_counts != expected_split_counts:
        raise ValueError(
            f"mib_full row {row.case_id!r} split counts do not match available pools."
        )
    if split_inventory.role_pool_counts != expected_role_counts:
        raise ValueError(
            f"mib_full row {row.case_id!r} role counts do not match available pools."
        )
    if split_inventory.split_pool_example_rows != expected_split_rows:
        raise ValueError(
            f"mib_full row {row.case_id!r} split example rows do not match pool counts."
        )
    if split_inventory.role_pool_example_rows != expected_role_rows:
        raise ValueError(
            f"mib_full row {row.case_id!r} role example rows do not match pool counts."
        )


def _verify_raw_circuit_statistics(row: BenchmarkCaseStatistics) -> None:
    raw_circuit = row.raw_circuit
    _require_count_mapping_total(
        raw_circuit.node_type_counts,
        expected_total=raw_circuit.node_count,
        field_name="node_type_counts",
        total_field_name="node_count",
        row=row,
    )
    _require_count_mapping_total(
        raw_circuit.edge_type_counts,
        expected_total=raw_circuit.edge_count,
        field_name="edge_type_counts",
        total_field_name="edge_count",
        row=row,
    )
    if raw_circuit.self_loop_count < 0:
        raise ValueError(
            f"mib_full row {row.case_id!r} has a negative "
            "raw_circuit.self_loop_count."
        )
    if raw_circuit.self_loop_count > raw_circuit.edge_count:
        raise ValueError(
            f"mib_full row {row.case_id!r} raw_circuit.self_loop_count "
            "exceeds raw_circuit.edge_count."
        )
    if raw_circuit.isolated_node_count < 0:
        raise ValueError(
            f"mib_full row {row.case_id!r} has a negative "
            "raw_circuit.isolated_node_count."
        )
    if raw_circuit.isolated_node_count > raw_circuit.node_count:
        raise ValueError(
            f"mib_full row {row.case_id!r} raw_circuit.isolated_node_count "
            "exceeds raw_circuit.node_count."
        )
    max_edges = raw_circuit.node_count * max(raw_circuit.node_count - 1, 0)
    expected_density = 0.0 if max_edges == 0 else raw_circuit.edge_count / max_edges
    _require_float_close(
        raw_circuit.density_directed_no_self,
        expected_density,
        f"mib_full row {row.case_id!r} raw_circuit.density_directed_no_self",
    )
    _require_summary_count(
        raw_circuit.in_degree.count,
        expected_total=raw_circuit.node_count,
        field_name="in_degree",
        total_field_name="node_count",
        row=row,
    )
    _require_summary_count(
        raw_circuit.out_degree.count,
        expected_total=raw_circuit.node_count,
        field_name="out_degree",
        total_field_name="node_count",
        row=row,
    )
    _require_summary_mean_total(
        raw_circuit.in_degree,
        expected_total=raw_circuit.edge_count,
        field_name="in_degree",
        row=row,
    )
    _require_summary_mean_total(
        raw_circuit.out_degree,
        expected_total=raw_circuit.edge_count,
        field_name="out_degree",
        row=row,
    )
    for field_name in ("source_dim", "shared_dim", "dest_dim"):
        _require_summary_count(
            getattr(raw_circuit, field_name).count,
            expected_total=raw_circuit.edge_count,
            field_name=field_name,
            total_field_name="edge_count",
            row=row,
        )

    operator_shape_total = 0
    operator_source_kind_counts: Counter[str] = Counter()
    for key, count in raw_circuit.operator_shape_counts.items():
        parsed = OPERATOR_SHAPE_KEY_PATTERN.fullmatch(key)
        if parsed is None:
            raise ValueError(
                f"mib_full row {row.case_id!r} has non-canonical "
                f"raw_circuit.operator_shape_counts key {key!r}."
            )
        source_kind = parsed.group("source_kind")
        try:
            canonical_source_kind = canonicalize_raw_graph_source_state_kind(source_kind)
        except ValueError as exc:
            raise ValueError(
                f"mib_full row {row.case_id!r} has unsupported "
                f"raw_circuit.operator_shape_counts source kind {source_kind!r}."
            ) from exc
        if source_kind != canonical_source_kind:
            raise ValueError(
                f"mib_full row {row.case_id!r} has non-canonical "
                f"raw_circuit.operator_shape_counts source kind {source_kind!r}."
            )
        source_dim = int(parsed.group("source_dim"))
        vocab_size = int(parsed.group("vocab_size"))
        position_size = int(parsed.group("position_size"))
        if source_kind == "dense" and (vocab_size != 0 or position_size != 0):
            raise ValueError(
                f"mib_full row {row.case_id!r} has dense operator-shape metadata "
                f"with vocab={vocab_size} pos={position_size}."
            )
        if source_kind == "token_position_coefficients":
            if vocab_size <= 0 or source_dim != vocab_size + position_size:
                raise ValueError(
                    f"mib_full row {row.case_id!r} has token-position "
                    f"operator-shape metadata inconsistent with source_dim."
                )
        if count <= 0:
            raise ValueError(
                f"mib_full row {row.case_id!r} has non-positive "
                f"raw_circuit.operator_shape_counts count for {key!r}."
            )
        operator_source_kind_counts[source_kind] += int(count)
        operator_shape_total += int(count)
    if operator_shape_total != raw_circuit.edge_count:
        raise ValueError(
            f"mib_full row {row.case_id!r} raw_circuit.operator_shape_counts "
            "total does not match raw_circuit.edge_count."
        )
    _require_count_mapping_total(
        raw_circuit.source_state_kind_counts,
        expected_total=raw_circuit.edge_count,
        field_name="source_state_kind_counts",
        total_field_name="edge_count",
        row=row,
    )
    if raw_circuit.source_state_kind_counts != dict(
        sorted(operator_source_kind_counts.items())
    ):
        raise ValueError(
            f"mib_full row {row.case_id!r} source_state_kind_counts do not "
            "match raw_circuit.operator_shape_counts."
        )
    _verify_line_graph_statistics(
        row.raw_circuit.line_graph,
        expected_node_count=raw_circuit.edge_count,
        field_name="raw_circuit.line_graph",
        row=row,
    )
    _verify_layer_module_head_statistics(
        row.raw_circuit.layer_module_head,
        expected_node_count=raw_circuit.node_count,
        field_name="raw_circuit.layer_module_head",
        row=row,
    )


def _verify_line_graph_statistics(
    line_graph,
    *,
    expected_node_count: int,
    field_name: str,
    row: BenchmarkCaseStatistics,
) -> None:
    if line_graph.node_count != expected_node_count:
        raise ValueError(
            f"mib_full row {row.case_id!r} {field_name}.node_count does not "
            "match the expected circuit-edge count."
        )
    if line_graph.edge_count < 0:
        raise ValueError(
            f"mib_full row {row.case_id!r} has a negative {field_name}.edge_count."
        )
    if (
        line_graph.self_loop_count < 0
        or line_graph.self_loop_count > line_graph.edge_count
    ):
        raise ValueError(
            f"mib_full row {row.case_id!r} has invalid {field_name}.self_loop_count."
        )
    if (
        line_graph.isolated_node_count < 0
        or line_graph.isolated_node_count > line_graph.node_count
    ):
        raise ValueError(
            f"mib_full row {row.case_id!r} has invalid "
            f"{field_name}.isolated_node_count."
        )
    max_edges = line_graph.node_count * max(line_graph.node_count - 1, 0)
    expected_density = (
        0.0
        if max_edges == 0
        else (line_graph.edge_count - line_graph.self_loop_count) / max_edges
    )
    _require_float_close(
        line_graph.density_directed_no_self,
        expected_density,
        f"{row.case_id}.{field_name}.density_directed_no_self",
    )
    _require_summary_count(
        line_graph.in_degree.count,
        expected_total=line_graph.node_count,
        field_name=f"{field_name}.in_degree",
        total_field_name=f"{field_name}.node_count",
        row=row,
    )
    _require_summary_count(
        line_graph.out_degree.count,
        expected_total=line_graph.node_count,
        field_name=f"{field_name}.out_degree",
        total_field_name=f"{field_name}.node_count",
        row=row,
    )
    _require_summary_mean_total(
        line_graph.in_degree,
        expected_total=line_graph.edge_count,
        field_name=f"{field_name}.in_degree",
        row=row,
    )
    _require_summary_mean_total(
        line_graph.out_degree,
        expected_total=line_graph.edge_count,
        field_name=f"{field_name}.out_degree",
        row=row,
    )
    pivot_total = sum(int(count) for count in line_graph.pivot_node_type_counts.values())
    if pivot_total != line_graph.pivot_node_count:
        raise ValueError(
            f"mib_full row {row.case_id!r} {field_name}.pivot_node_type_counts "
            "does not match pivot_node_count."
        )
    _require_equal(
        line_graph.pivot_multiplicity.count,
        line_graph.pivot_node_count,
        f"{row.case_id}.{field_name}.pivot_multiplicity.count",
    )
    if line_graph.pivot_node_count == 0 and line_graph.edge_count != 0:
        raise ValueError(
            f"mib_full row {row.case_id!r} has line edges without pivot nodes."
        )
    if line_graph.pivot_node_count > 0:
        _require_summary_mean_total(
            line_graph.pivot_multiplicity,
            expected_total=line_graph.edge_count,
            field_name=f"{field_name}.pivot_multiplicity",
            row=row,
        )


def _verify_layer_module_head_statistics(
    summary,
    *,
    expected_node_count: int,
    field_name: str,
    row: BenchmarkCaseStatistics,
) -> None:
    layer_total = sum(int(count) for count in summary.layer_counts.values())
    module_total = sum(int(count) for count in summary.module_type_counts.values())
    if layer_total != expected_node_count:
        raise ValueError(
            f"mib_full row {row.case_id!r} {field_name}.layer_counts total "
            "does not match node count."
        )
    if module_total != expected_node_count:
        raise ValueError(
            f"mib_full row {row.case_id!r} {field_name}.module_type_counts total "
            "does not match node count."
        )
    for mapping_name, mapping in (
        ("layer_counts", summary.layer_counts),
        ("module_type_counts", summary.module_type_counts),
        ("head_counts", summary.head_counts),
    ):
        for key, count in mapping.items():
            if not str(key).strip() or int(count) <= 0:
                raise ValueError(
                    f"mib_full row {row.case_id!r} has invalid "
                    f"{field_name}.{mapping_name} entry {key!r}."
                )
    if summary.attention_head_count != len(summary.head_counts):
        raise ValueError(
            f"mib_full row {row.case_id!r} {field_name}.attention_head_count "
            "does not match head_counts."
        )


def _require_count_mapping_total(
    counts: Mapping[str, int],
    *,
    expected_total: int,
    field_name: str,
    total_field_name: str,
    row: BenchmarkCaseStatistics,
) -> None:
    total = 0
    for key, count in counts.items():
        if not key.strip():
            raise ValueError(
                f"mib_full row {row.case_id!r} has an empty "
                f"raw_circuit.{field_name} key."
            )
        if count <= 0:
            raise ValueError(
                f"mib_full row {row.case_id!r} has non-positive "
                f"raw_circuit.{field_name} count for {key!r}."
            )
        total += int(count)
    if total != expected_total:
        raise ValueError(
            f"mib_full row {row.case_id!r} raw_circuit.{field_name} total "
            f"does not match raw_circuit.{total_field_name}."
        )


def _require_summary_count(
    count: int,
    *,
    expected_total: int,
    field_name: str,
    total_field_name: str,
    row: BenchmarkCaseStatistics,
) -> None:
    if count != expected_total:
        raise ValueError(
            f"mib_full row {row.case_id!r} raw_circuit.{field_name}.count "
            f"does not match raw_circuit.{total_field_name}."
        )


def _require_summary_mean_total(
    summary: NumericSummary,
    *,
    expected_total: int,
    field_name: str,
    row: BenchmarkCaseStatistics,
) -> None:
    if summary.mean is None:
        raise ValueError(
            f"mib_full row {row.case_id!r} raw_circuit.{field_name}.mean "
            "is missing."
        )
    mean = float(summary.mean)
    if not math.isfinite(mean):
        raise ValueError(
            f"mib_full row {row.case_id!r} raw_circuit.{field_name}.mean "
            "is not finite."
        )
    observed_total = mean * int(summary.count)
    tolerance = max(1e-9, 1e-12 * max(1.0, abs(float(expected_total))))
    if abs(observed_total - float(expected_total)) > tolerance:
        raise ValueError(
            f"mib_full row {row.case_id!r} raw_circuit.{field_name}.mean "
            f"does not imply raw_circuit.edge_count {expected_total}."
        )


def _expected_pool_group_counts(
    pool_example_counts: Mapping[str, int],
    *,
    grouping: str,
) -> tuple[dict[str, int], dict[str, int]]:
    pool_counts: Counter[str] = Counter()
    example_rows: Counter[str] = Counter()
    for pool, example_count in pool_example_counts.items():
        if grouping == "split":
            group = feature_bank_pool_split(pool)
        elif grouping == "role":
            group = feature_bank_pool_role(pool)
        else:
            raise ValueError(f"Unknown pool grouping {grouping!r}.")
        pool_counts[group] += 1
        example_rows[group] += int(example_count)
    return dict(sorted(pool_counts.items())), dict(sorted(example_rows.items()))


def _require_relative_feature_path(path: str, *, expected: str, context: str) -> None:
    if path != expected:
        raise ValueError(f"{context} must be {expected!r}, got {path!r}.")
    if Path(path).is_absolute() or "\\" in path:
        raise ValueError(f"{context} must be a POSIX relative path, got {path!r}.")


def _require_schema(payload: Mapping[str, object], *, context: str) -> None:
    _require_equal(
        payload.get("schema_version"),
        BENCHMARK_STATISTICS_SCHEMA_VERSION,
        f"{context}.schema_version",
    )


def _required_mapping(
    payload: Mapping[str, object],
    key: str,
    *,
    context: str,
) -> Mapping[str, object]:
    if key not in payload:
        raise ValueError(f"{context} is missing {key!r}.")
    return _as_mapping(payload[key], context=f"{context}.{key}")


def _required_sequence(
    payload: Mapping[str, object],
    key: str,
    *,
    context: str,
) -> Sequence[object]:
    if key not in payload:
        raise ValueError(f"{context} is missing {key!r}.")
    value = payload[key]
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{context}.{key} must be an array.")
    return value


def _as_mapping(value: object, *, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be an object.")
    return value


def _required_int(
    payload: Mapping[str, object],
    key: str,
    *,
    context: str,
) -> int:
    if key not in payload:
        raise ValueError(f"{context} is missing {key!r}.")
    return int(payload[key])


def _require_equal(observed: object, expected: object, context: str) -> None:
    if observed != expected:
        raise ValueError(f"{context} must be {expected!r}, got {observed!r}.")


def _require_float_close(observed: float, expected: float, context: str) -> None:
    if abs(float(observed) - float(expected)) > 1e-12:
        raise ValueError(f"{context} must be {expected!r}, got {observed!r}.")


def main() -> None:
    args = parse_args()
    verify_artifact(
        args.artifact,
        contract=args.contract,
        shard_root=args.shard_root,
        feature_bank_root_name=args.feature_bank_root_name,
    )
    print(f"Verified {args.contract} benchmark statistics: {args.artifact}")


if __name__ == "__main__":
    main()
