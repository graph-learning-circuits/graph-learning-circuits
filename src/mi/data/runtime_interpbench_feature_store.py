"""Compute InterpBench features in memory when training requests them."""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence

import torch
from torch import Tensor

from mi.data.feature_bank import (
    GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
    INTERPBENCH_MAINTAINED_TRAIN_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_TRAIN_SUPPORT_SIZE,
    INTERPBENCH_MAINTAINED_VAL_QUERY_SIZE,
    INTERPBENCH_MAINTAINED_VAL_SUPPORT_SIZE,
    INTERPBENCH_RAW_FEATURE_VERSION,
    FeatureBankCaseManifest,
    FeatureBankGraphSpec,
    FeatureBankLayout,
    FeatureBankPool,
    FeatureBankShard,
    FeatureGradientFamily,
    FeatureInputBoundaryKind,
    FeaturePositionAxisKind,
    FeatureRepresentationKind,
    default_feature_bank_metadata,
)
from mi.data.feature_bank_dataset import FeatureBankCaseStore
from mi.data.interpbench import load_interpbench_task
from mi.data.interpbench_case_adapter import build_interpbench_requested_pools
from mi.data.interpbench_feature_bank import (
    AutoCircuitComponentFeatureExtractor,
    build_autocircuit_raw_graph_payload,
    materialize_behavior_pool_payload,
    materialize_prompt_pool_payload,
)
from mi.data.interpbench_training_labels import (
    build_interpbench_training_label_graph,
    describe_interpbench_behavior_metric,
)
from mi.graphs.from_auto_circuit import CircuitGraphBuilder
from mi.graphs.raw_graph_artifact import RawGraphArtifact, coerce_raw_graph_artifact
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
            **default_feature_bank_metadata(
                dynamic_payload_format=GROUPED_EDGE_COMPONENT_STATES_COMPLETE_ROLES_PAYLOAD_FORMAT,
                gradient_family=FeatureGradientFamily.SINGLE_POINT,
                representation_kind=FeatureRepresentationKind.RAW_COMPONENT,
                position_axis_kind=FeaturePositionAxisKind.EXPLICIT_MASKED,
                input_boundary_kind=FeatureInputBoundaryKind.TOKEN_POSITION_COEFFICIENTS,
            ),
            "feature_source": "runtime_interpbench",
            "train_support_size": int(train_support_size),
            "train_query_size": int(train_query_size),
            "val_support_size": int(val_support_size),
            "val_query_size": int(val_query_size),
        },
    )


class RuntimeInterpBenchCaseStore(FeatureBankCaseStore):
    """Compute the features of each pool from the InterpBench model on request.

    The store keeps the features in memory and has the interface of FeatureBankCaseStore.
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
            raise ValueError(f"Expected a positive batch_size, got {batch_size}.")
        self.data_root = get_data_dir()
        self.batch_size = int(batch_size)
        self.materialize_device = str(materialize_device)
        self._runtime_pool_payloads: dict[FeatureBankPool, dict[str, Tensor]] = {}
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

    def _load_patch_model_graph(
        self,
    ):
        case_id = self.manifest.case_id
        task = load_interpbench_task(case_id, device=self.materialize_device)
        patch_model, gt_edge_set = build_interpbench_training_label_graph(
            task,
            device=self.materialize_device,
        )
        builder = CircuitGraphBuilder()
        graph_data = builder.build(patch_model, ground_truth_edges=gt_edge_set)
        raw_graph_payload = build_autocircuit_raw_graph_payload(
            patch_model=patch_model,
            graph_data=graph_data,
        )
        raw_graph = coerce_raw_graph_artifact(raw_graph_payload)
        return task, patch_model, graph_data, raw_graph

    def _materialize_raw_graph(self) -> None:
        if self._raw_graph is not None:
            return
        started_at = time.perf_counter()
        task, patch_model, graph_data, raw_graph = self._load_patch_model_graph()
        self._raw_graph = raw_graph
        del graph_data
        del patch_model
        del task
        gc.collect()
        _empty_cuda_cache_after_materialization(self.materialize_device)
        elapsed_s = time.perf_counter() - started_at
        print(
            "[runtime-feature-store] built graph "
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
            return self._runtime_pool_payloads[pool]
        if pool not in (*_RUNTIME_PROMPT_POOLS, *_RUNTIME_BEHAVIOR_POOLS):
            raise KeyError(
                f"Pool {pool.value!r} is not available at run time "
                f"for case {self.manifest.case_id}."
            )
        started_at = time.perf_counter()
        if pool in _RUNTIME_BEHAVIOR_POOLS:
            task = load_interpbench_task(
                self.manifest.case_id,
                device=self.materialize_device,
            )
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
            elapsed_s = time.perf_counter() - started_at
            print(
                "[runtime-feature-store] computed "
                f"interpbench/{self.manifest.case_id} {pool.value} "
                f"in {elapsed_s:.1f}s",
                flush=True,
            )
            return payload
        task, patch_model, graph_data, raw_graph = self._load_patch_model_graph()
        self._raw_graph = raw_graph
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
        payload = materialize_prompt_pool_payload(
            requested.pools[pool],
            pool=pool,
            extractor=extractor,
            raw_graph_payload=raw_graph,
            require_complete_component_roles=True,
        )
        if cacheable:
            self._runtime_pool_payloads[pool] = payload
        del extractor
        del requested
        del graph_data
        del patch_model
        del task
        gc.collect()
        _empty_cuda_cache_after_materialization(self.materialize_device)
        elapsed_s = time.perf_counter() - started_at
        print(
            "[runtime-feature-store] computed "
            f"interpbench/{self.manifest.case_id} {pool.value} "
            f"in {elapsed_s:.1f}s",
            flush=True,
        )
        return payload

    def load_raw_graph(self) -> RawGraphArtifact:
        """Return the graph of the case and build it on first use."""
        self._materialize_raw_graph()
        if self._raw_graph is None:
            raise RuntimeError("Failed to build the graph of the case.")
        return self._raw_graph

    def load_pool_payload(
        self,
        pool: FeatureBankPool,
        *,
        cacheable: bool = True,
    ) -> dict[str, Tensor]:
        """Return the feature tensors of one pool.

        With ``cacheable``, the store keeps the tensors for later calls.
        """
        try:
            payload = self._materialize_pool(pool, cacheable=cacheable)
        except KeyError as exc:
            raise KeyError(
                f"Pool {pool.value!r} is not available at run time "
                f"for case {self.manifest.case_id}."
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
    """Return one runtime store per case, sorted by case ID."""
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
            f"Expected a positive train_support_size, got {train_support_size!r}."
        )
    if resolved_val_support_size <= 0:
        raise ValueError(
            f"Expected a positive val_support_size, got {val_support_size!r}."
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
