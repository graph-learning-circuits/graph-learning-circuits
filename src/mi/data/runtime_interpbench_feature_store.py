"""Runtime InterpBench feature stores for line-graph training.

This module provides the same store interface as cached feature banks while
materializing the raw graph and prompt-pool tensors in memory from staged
InterpBench artifacts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import gc
import time
from typing import cast

import torch
from torch import Tensor

from mi.data.feature_bank import (
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    INTERPBENCH_RAW_FEATURE_VERSION,
    LineGraphGradientFamily,
    LineGraphInputBoundaryKind,
    LineGraphPositionAxisKind,
    LineGraphRepresentationKind,
    default_line_graph_feature_metadata,
)
from mi.data.interpbench import load_interpbench_task
from mi.data.interpbench_case_adapter import build_interpbench_requested_pools
from mi.data.interpbench_feature_bank import (
    AutoCircuitComponentFeatureExtractor,
    build_autocircuit_raw_graph_payload,
    materialize_behavior_pool_payload,
    materialize_prompt_pool_payload,
)
from mi.data.interpbench_training_labels import build_interpbench_training_label_graph
from mi.data.interpbench_training_labels import describe_interpbench_behavior_metric
from mi.data.line_graph_feature_bank import FeatureBankCaseStore
from mi.evaluation.runtime_timing import synchronize_runtime_devices
from mi.graphs import CircuitGraphBuilder
from mi.graphs.raw_graph_artifact import RawGraphArtifact, coerce_raw_graph_artifact
from mi.utils.memory_profile import profile_mark, profiled_stage
from mi.utils.paths import get_data_dir


_RUNTIME_PROMPT_POOLS = (
    FeatureBankPool.TRAIN_SUPPORT,
    FeatureBankPool.TRAIN_QUERY,
    FeatureBankPool.VAL_SUPPORT,
    FeatureBankPool.VAL_QUERY,
)

_RUNTIME_BEHAVIOR_POOLS = (
    FeatureBankPool.TRAIN_BEHAVIOR,
    FeatureBankPool.VAL_BEHAVIOR,
)


def summarize_runtime_interpbench_materialization(
    stores: Sequence[RuntimeInterpBenchCaseStore],
) -> dict[str, object]:
    """Summarize completed runtime materialization across case stores."""
    timings = [store.runtime_materialization_timing() for store in stores]
    metadata = [
        cast(Mapping[str, object], timing["metadata"])
        for timing in timings
    ]
    total_s = sum(float(timing["total_s"]) for timing in timings)
    return {
        "schema_version": 1,
        "total_s": total_s,
        "stages": {"runtime_case_materialization_s": total_s},
        "metadata": {
            "case_count": len(stores),
            "materialized_case_count": sum(
                int(item["materialization_count"]) > 0 for item in metadata
            ),
            "materialization_count": sum(
                int(item["materialization_count"]) for item in metadata
            ),
            "cache_hit_count": sum(int(item["cache_hit_count"]) for item in metadata),
        },
    }


def _materialization_uses_cuda(device: str) -> bool:
    try:
        return torch.device(device).type == "cuda"
    except (RuntimeError, ValueError):
        return str(device).strip().lower().startswith("cuda")


def _empty_cuda_cache_after_materialization(device: str) -> None:
    if _materialization_uses_cuda(device) and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _runtime_manifest(
    case_id: str,
    *,
    train_support_size: int,
    train_query_size: int,
    val_support_size: int,
    val_query_size: int,
) -> FeatureBankCaseManifest:
    example_counts = {
        FeatureBankPool.TRAIN_SUPPORT: int(train_support_size),
        FeatureBankPool.TRAIN_QUERY: int(train_query_size),
        FeatureBankPool.VAL_SUPPORT: int(val_support_size),
        FeatureBankPool.VAL_QUERY: int(val_query_size),
        FeatureBankPool.TRAIN_BEHAVIOR: int(train_query_size),
        FeatureBankPool.VAL_BEHAVIOR: int(val_query_size),
    }
    shards = tuple(
        FeatureBankShard(
            pool=pool,
            relative_path=f"runtime/{pool.value}.pt",
            example_count=example_counts[pool],
            tensors=(),
        )
        for pool in (*_RUNTIME_PROMPT_POOLS, *_RUNTIME_BEHAVIOR_POOLS)
    )
    return FeatureBankCaseManifest(
        benchmark="interpbench",
        case_id=str(case_id),
        feature_version=INTERPBENCH_RAW_FEATURE_VERSION,
        graph=FeatureBankGraphSpec(
            relative_path="runtime/graph.pt",
            num_nodes=0,
            num_edges=0,
            graph_hash=None,
        ),
        shards=shards,
        metadata={
            **default_line_graph_feature_metadata(
                dynamic_payload_format=GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
                gradient_family=LineGraphGradientFamily.SINGLE_POINT,
                representation_kind=LineGraphRepresentationKind.RAW_COMPONENT,
                position_axis_kind=LineGraphPositionAxisKind.EXPLICIT_MASKED,
                input_boundary_kind=LineGraphInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS,
            ),
            "feature_source": "runtime_interpbench",
            "train_support_size": int(train_support_size),
            "train_query_size": int(train_query_size),
            "val_support_size": int(val_support_size),
            "val_query_size": int(val_query_size),
        },
    )


class RuntimeInterpBenchCaseStore(FeatureBankCaseStore):
    """Line-graph case store backed by staged InterpBench artifacts.

    The store lazily reconstructs the same raw grouped payloads that the
    offline feature-bank writer would have saved, but keeps them in process
    memory and exposes them through the standard ``FeatureBankCaseStore``
    loading methods.
    """

    def __init__(
        self,
        case_id: str,
        *,
        batch_size: int,
        materialize_device: str = "cpu",
        train_support_size: int = INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
        train_query_size: int = INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
        val_support_size: int = INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
        val_query_size: int = INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    ) -> None:
        if int(batch_size) <= 0:
            raise ValueError(
                "Runtime InterpBench store requires positive batch_size, "
                f"got {batch_size}."
            )
        self.data_root = get_data_dir()
        self.batch_size = int(batch_size)
        self.materialize_device = str(materialize_device)
        self._runtime_pool_payloads: dict[FeatureBankPool, dict[str, Tensor]] = {}
        self._runtime_materialization_elapsed_s = 0.0
        self._runtime_materialization_count = 0
        self._runtime_cache_hit_count = 0
        super().__init__(
            FeatureBankLayout(self.data_root / "runtime_feature_store"),
            _runtime_manifest(
                str(case_id),
                train_support_size=int(train_support_size),
                train_query_size=int(train_query_size),
                val_support_size=int(val_support_size),
                val_query_size=int(val_query_size),
            ),
        )

    def runtime_materialization_timing(self) -> dict[str, object]:
        """Return completed materialization time and existing in-process hits."""
        return {
            "schema_version": 1,
            "total_s": self._runtime_materialization_elapsed_s,
            "stages": {
                "runtime_case_materialization_s": (
                    self._runtime_materialization_elapsed_s
                )
            },
            "metadata": {
                "case_id": self.manifest.case_id,
                "materialization_count": self._runtime_materialization_count,
                "cache_hit_count": self._runtime_cache_hit_count,
            },
        }

    def _load_patch_model_graph(
        self,
        details: str,
    ):
        case_id = self.manifest.case_id
        with profiled_stage(f"runtime_interpbench load_task {details}"):
            task = load_interpbench_task(case_id, device=self.materialize_device)
        with profiled_stage(f"runtime_interpbench patchable_model {details}"):
            patch_model, gt_edge_set = build_interpbench_training_label_graph(
                task,
                device=self.materialize_device,
            )
        builder = CircuitGraphBuilder()
        with profiled_stage(f"runtime_interpbench graph {details}", patch_model):
            graph_data = builder.build(patch_model, ground_truth_edges=gt_edge_set)
        with profiled_stage(f"runtime_interpbench raw_graph {details}", patch_model):
            raw_graph_payload = build_autocircuit_raw_graph_payload(
                patch_model=patch_model,
                graph_data=graph_data,
            )
            raw_graph = coerce_raw_graph_artifact(raw_graph_payload)
        return task, patch_model, graph_data, raw_graph

    def _materialize_raw_graph(self) -> None:
        if self._raw_graph is not None:
            self._runtime_cache_hit_count += 1
            return
        synchronize_runtime_devices(self.materialize_device)
        started_at = time.perf_counter()
        details = (
            f"case={self.manifest.case_id} batch_size={self.batch_size} "
            f"device={self.materialize_device}"
        )
        task, patch_model, graph_data, raw_graph = self._load_patch_model_graph(details)
        self._raw_graph = raw_graph
        profile_mark(
            "runtime_interpbench raw_graph materialized",
            raw_graph.edge_index,
            case_id=self.manifest.case_id,
            num_nodes=int(raw_graph.num_nodes),
            num_edges=int(raw_graph.num_edges),
        )
        del graph_data
        del patch_model
        del task
        gc.collect()
        _empty_cuda_cache_after_materialization(self.materialize_device)
        synchronize_runtime_devices(self.materialize_device)
        elapsed_s = time.perf_counter() - started_at
        self._runtime_materialization_elapsed_s += elapsed_s
        self._runtime_materialization_count += 1
        print(
            "[runtime-feature-store] materialized raw graph "
            f"interpbench/{self.manifest.case_id} in {elapsed_s:.1f}s",
            flush=True,
        )

    def _materialize_pool(
        self,
        pool: FeatureBankPool,
        *,
        cacheable: bool = True,
    ) -> dict[str, Tensor]:
        if cacheable and pool in self._runtime_pool_payloads:
            self._runtime_cache_hit_count += 1
            return self._runtime_pool_payloads[pool]
        if pool not in (*_RUNTIME_PROMPT_POOLS, *_RUNTIME_BEHAVIOR_POOLS):
            raise KeyError(
                f"Runtime InterpBench store for case {self.manifest.case_id} "
                f"does not provide pool {pool.value!r}."
            )
        synchronize_runtime_devices(self.materialize_device)
        started_at = time.perf_counter()
        details = (
            f"case={self.manifest.case_id} batch_size={self.batch_size} "
            f"device={self.materialize_device} pool={pool.value}"
        )
        if pool in _RUNTIME_BEHAVIOR_POOLS:
            with profiled_stage(f"runtime_interpbench load_task {details}"):
                task = load_interpbench_task(
                    self.manifest.case_id,
                    device=self.materialize_device,
                )
            with profiled_stage(f"runtime_interpbench requested_pool {details}"):
                requested = build_interpbench_requested_pools(
                    task,
                    pools=(pool,),
                    batch_size=self.batch_size,
                    train_query_size=int(self.manifest.metadata["train_query_size"]),
                    val_query_size=int(self.manifest.metadata["val_query_size"]),
                    train_support_size=int(self.manifest.metadata["train_support_size"]),
                    val_support_size=int(self.manifest.metadata["val_support_size"]),
                    device=self.materialize_device,
                )
            metric_name = describe_interpbench_behavior_metric(
                requested.case_name,
                bool(requested.benchmark_case.is_categorical()),
            )
            self.manifest.metadata["case_name"] = requested.case_name
            self.manifest.metadata["metric_name"] = metric_name
            with profiled_stage(
                f"runtime_interpbench materialize_behavior {pool.value} {details}",
            ):
                payload = materialize_behavior_pool_payload(
                    requested.pools[pool],
                    pool=pool,
                )
            if cacheable:
                self._runtime_pool_payloads[pool] = payload
            del requested
            del task
            gc.collect()
            _empty_cuda_cache_after_materialization(self.materialize_device)
            synchronize_runtime_devices(self.materialize_device)
            elapsed_s = time.perf_counter() - started_at
            self._runtime_materialization_elapsed_s += elapsed_s
            self._runtime_materialization_count += 1
            print(
                "[runtime-feature-store] materialized "
                f"interpbench/{self.manifest.case_id} {pool.value} "
                f"in {elapsed_s:.1f}s",
                flush=True,
            )
            return payload
        task, patch_model, graph_data, raw_graph = self._load_patch_model_graph(details)
        self._raw_graph = raw_graph
        with profiled_stage(f"runtime_interpbench requested_pool {details}", patch_model):
            requested = build_interpbench_requested_pools(
                task,
                pools=(pool,),
                batch_size=self.batch_size,
                train_query_size=int(self.manifest.metadata["train_query_size"]),
                val_query_size=int(self.manifest.metadata["val_query_size"]),
                train_support_size=int(self.manifest.metadata["train_support_size"]),
                val_support_size=int(self.manifest.metadata["val_support_size"]),
                device=self.materialize_device,
            )
        metric_name = describe_interpbench_behavior_metric(
            requested.case_name,
            bool(requested.benchmark_case.is_categorical()),
        )
        self.manifest.metadata["case_name"] = requested.case_name
        self.manifest.metadata["metric_name"] = metric_name
        extractor = AutoCircuitComponentFeatureExtractor(
            patch_model=patch_model,
            graph_data=graph_data,
        )
        with profiled_stage(
            f"runtime_interpbench materialize_prompt {pool.value} {details}",
            patch_model,
        ):
            payload = materialize_prompt_pool_payload(
                requested.pools[pool],
                pool=pool,
                extractor=extractor,
                raw_graph_payload=raw_graph,
                require_complete_component_roles=True,
            )
        if cacheable:
            self._runtime_pool_payloads[pool] = payload
        profile_mark(
            "runtime_interpbench pool materialized",
            raw_graph.edge_index,
            case_id=self.manifest.case_id,
            pool=pool.value,
            num_nodes=int(raw_graph.num_nodes),
            num_edges=int(raw_graph.num_edges),
            pools=len(self._runtime_pool_payloads),
            cacheable=bool(cacheable),
        )
        del extractor
        del requested
        del graph_data
        del patch_model
        del task
        gc.collect()
        _empty_cuda_cache_after_materialization(self.materialize_device)
        synchronize_runtime_devices(self.materialize_device)
        elapsed_s = time.perf_counter() - started_at
        self._runtime_materialization_elapsed_s += elapsed_s
        self._runtime_materialization_count += 1
        print(
            "[runtime-feature-store] materialized "
            f"interpbench/{self.manifest.case_id} {pool.value} "
            f"in {elapsed_s:.1f}s",
            flush=True,
        )
        return payload

    def load_raw_graph(self) -> RawGraphArtifact:
        """Load or build the in-memory raw graph artifact."""
        self._materialize_raw_graph()
        if self._raw_graph is None:
            raise RuntimeError("Runtime InterpBench store did not materialize a raw graph.")
        return self._raw_graph

    def _load_pool_payload_from_disk(self, pool: FeatureBankPool) -> dict[str, Tensor]:
        del pool
        raise RuntimeError("Runtime InterpBench stores do not read pool payloads from disk.")

    def load_pool_payload(
        self,
        pool: FeatureBankPool,
        *,
        cacheable: bool = True,
    ) -> dict[str, Tensor]:
        """Return one in-memory prompt or behavior payload."""
        try:
            payload = self._materialize_pool(pool, cacheable=cacheable)
        except KeyError as exc:
            raise KeyError(
                f"Runtime InterpBench store for case {self.manifest.case_id} "
                f"does not provide pool {pool.value!r}."
            ) from exc
        return {key: value.detach() for key, value in payload.items()}


def select_runtime_interpbench_case_stores(
    case_ids: Sequence[str],
    *,
    batch_size: int,
    materialize_device: str = "cpu",
    train_support_size: int | None = None,
    val_support_size: int | None = None,
) -> dict[str, RuntimeInterpBenchCaseStore]:
    """Build runtime stores for one ordered InterpBench case set."""
    resolved_train_support_size = (
        INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE
        if train_support_size is None
        else int(train_support_size)
    )
    resolved_val_support_size = (
        INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE
        if val_support_size is None
        else int(val_support_size)
    )
    if resolved_train_support_size <= 0:
        raise ValueError(
            "Runtime InterpBench train_support_size must be positive, "
            f"got {train_support_size!r}."
        )
    if resolved_val_support_size <= 0:
        raise ValueError(
            "Runtime InterpBench val_support_size must be positive, "
            f"got {val_support_size!r}."
        )
    return {
        str(case_id): RuntimeInterpBenchCaseStore(
            str(case_id),
            batch_size=batch_size,
            materialize_device=materialize_device,
            train_support_size=resolved_train_support_size,
            val_support_size=resolved_val_support_size,
        )
        for case_id in sorted(str(case_id) for case_id in case_ids)
    }


__all__ = [
    "RuntimeInterpBenchCaseStore",
    "select_runtime_interpbench_case_stores",
    "summarize_runtime_interpbench_materialization",
]
