"""Mask-aware reductions for fixed-width factorized graph attention.

The random-feature formula follows the pinned official DAGformer
implementation, including its additive epsilon and attached per-head key
maximum.
Each query pool computes that maximum from exactly its participating keys.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Callable

import torch
from torch import Tensor

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
    normalize_graph_connectivity,
)
from mi.utils.memory_profile import profile_mark, profiled_stage


DAGFORMER_ATTENTION_QUADRATIC = "quadratic"
DAGFORMER_ATTENTION_FACTORIZED = "factorized"
DAGFORMER_ATTENTION_BACKENDS = (
    DAGFORMER_ATTENTION_QUADRATIC,
    DAGFORMER_ATTENTION_FACTORIZED,
)

DAGFORMER_UPSTREAM_COMMIT = "a8be0672eb09f5cfc31677d644b584474011ff7e"
DAGFORMER_QUADRATIC_OPERATOR_CONTRACT_VERSION = 2
DAGFORMER_FACTORIZED_OPERATOR_CONTRACT_VERSION = 4
DAGFORMER_FACTORIZED_FEATURE_MAP = "pinned_softmax_random_features_pool_specific"
DAGFORMER_FACTORIZED_MASK_PLAN_VERSION = 1
DAGFORMER_CANDIDATE_A = "A"
DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK = 30
DAGFORMER_CANDIDATE_A_PROJECTION_SEED = 0
DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER = 1e-6
DAGFORMER_CANDIDATE_A_TAU = 1.0
DAGFORMER_CANDIDATE_A_TAU_STATUS = "canonical_tau_1_0"
DAGFORMER_FACTORIZED_TEMPERATURE_FIDELITY_STATUS = "canonical_tau_1_0"
DAGFORMER_CANDIDATE_A_USE_GUMBEL = False
DAGFORMER_CANDIDATE_A_RB_ORDER = 0
DAGFORMER_CANDIDATE_A_USE_EDGE_LOSS = False
DAGFORMER_CANDIDATE_A_USE_BN = True
DAGFORMER_CANDIDATE_A_SAT = 0


def normalize_dagformer_attention_backend(value: str | None) -> str:
    """Return a supported attention backend name, raising on anything else."""
    resolved = (
        DAGFORMER_ATTENTION_QUADRATIC
        if value is None
        else str(value).strip().lower()
    )
    if resolved not in DAGFORMER_ATTENTION_BACKENDS:
        raise ValueError(
            "Unsupported DAGformer attention backend "
            f"{value!r}; expected one of {DAGFORMER_ATTENTION_BACKENDS}."
        )
    return resolved


def dagformer_operator_contract(
    *,
    attention_backend: str,
    random_feature_rank: int,
    projection_seed: int,
    numerical_stabilizer: float,
    dagformer_tau: float | None,
    projection_manifest: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return the operator identity a checkpoint must match to be loadable."""
    backend = normalize_dagformer_attention_backend(attention_backend)
    if (
        isinstance(random_feature_rank, bool)
        or not isinstance(random_feature_rank, Integral)
        or int(random_feature_rank) <= 0
    ):
        raise ValueError("DAGformer random_feature_rank must be positive.")
    if (
        isinstance(projection_seed, bool)
        or not isinstance(projection_seed, Integral)
        or int(projection_seed) < 0
    ):
        raise ValueError("DAGformer projection_seed must be non-negative.")
    if isinstance(numerical_stabilizer, bool) or not isinstance(
        numerical_stabilizer,
        Real,
    ):
        raise ValueError(
            "DAGformer numerical_stabilizer must be finite and non-negative."
        )
    stabilizer = float(numerical_stabilizer)
    if not math.isfinite(stabilizer) or stabilizer < 0.0:
        raise ValueError(
            "DAGformer numerical_stabilizer must be finite and non-negative."
        )
    resolved_tau = (
        require_resolved_dagformer_tau(dagformer_tau)
        if backend == DAGFORMER_ATTENTION_FACTORIZED
        else None
    )
    base: dict[str, object] = {
        "version": (
            DAGFORMER_FACTORIZED_OPERATOR_CONTRACT_VERSION
            if backend == DAGFORMER_ATTENTION_FACTORIZED
            else DAGFORMER_QUADRATIC_OPERATOR_CONTRACT_VERSION
        ),
        "attention_backend": backend,
        "upstream_commit": DAGFORMER_UPSTREAM_COMMIT,
        "mask_plan_version": DAGFORMER_FACTORIZED_MASK_PLAN_VERSION,
    }
    if backend == DAGFORMER_ATTENTION_FACTORIZED:
        base.update(
            {
                "feature_map": DAGFORMER_FACTORIZED_FEATURE_MAP,
                "random_feature_rank": int(random_feature_rank),
                "projection_seed": int(projection_seed),
                "numerical_stabilizer": stabilizer,
                "query_additive_stabilizer": stabilizer,
                "key_additive_stabilizer": stabilizer,
                "query_stabilization_policy": "pinned_per_node_feature_max",
                "key_stabilization_policy": "pinned_per_pool_feature_max",
                "key_stabilization_gradient_policy": "upstream_attached",
                "complete_dag_prefix_policy": (
                    "exclusive_running_max_with_rescaled_exponential_statistics"
                ),
                "complete_dag_empty_prefix_policy": (
                    "strict_zero_with_unread_branch_isolation"
                ),
                "tied_maximum_source_policy": (
                    "minimum_flattened_source_index_per_pool_and_head"
                ),
                "tied_maximum_feature_policy": "lowest_random_feature_index",
                "singleton_pool_policy": "exact_value_identity_with_positive_epsilon",
                "epsilon_policy": "additive_query_and_key_random_feature_epsilon",
                "no_edge_policy": "strict_zero_with_zero_gradients_for_nonfinite_inputs",
                "dagformer_tau": resolved_tau,
                "dagformer_tau_status": (
                    DAGFORMER_CANDIDATE_A_TAU_STATUS
                    if resolved_tau == DAGFORMER_CANDIDATE_A_TAU
                    else "explicit_noncanonical_runtime_value"
                ),
                "quadratic_temperature_policy": "tau_ignored",
                "factorized_temperature_scaling": (
                    "query_and_key_divided_by_sqrt_dagformer_tau"
                ),
                "temperature_fidelity_status": (
                    DAGFORMER_FACTORIZED_TEMPERATURE_FIDELITY_STATUS
                    if resolved_tau == DAGFORMER_CANDIDATE_A_TAU
                    else "explicit_noncanonical_temperature"
                ),
                "launch_ready": projection_manifest is not None,
                "projection_policy": "fixed_persistent_buffer",
                "projection_seed_policy": "base_seed_plus_layer_index",
                "projection_manifest": (
                    None if projection_manifest is None else dict(projection_manifest)
                ),
                "accumulation_dtype": (
                    "attention_and_relation_float32_for_float16_and_bfloat16"
                ),
                "output_dtype_policy": "cast_to_value_dtype",
            }
        )
    else:
        base.update(
            {
                "feature_map": "exact_sparse_dot_product_softmax",
                "random_feature_rank": None,
                "projection_seed": None,
                "numerical_stabilizer": None,
                "query_additive_stabilizer": None,
                "key_additive_stabilizer": None,
                "query_stabilization_policy": None,
                "key_stabilization_policy": None,
                "log_feature_clamp": None,
                "tied_maximum_source_policy": None,
                "tied_maximum_feature_policy": None,
                "singleton_pool_policy": None,
                "epsilon_policy": None,
                "no_edge_policy": None,
                "dagformer_tau": None,
                "dagformer_tau_status": None,
                "quadratic_temperature_policy": "tau_ignored",
                "factorized_temperature_scaling": None,
                "temperature_fidelity_status": None,
                "launch_ready": True,
                "projection_policy": None,
                "projection_seed_policy": None,
                "projection_manifest": None,
                "accumulation_dtype": None,
                "output_dtype_policy": None,
            }
        )
    return base


def normalize_dagformer_tau(
    value: object,
) -> float:
    """Normalize an explicit factorized-attention temperature."""
    if value is None:
        raise ValueError(
            "dagformer_tau must be explicit before factorized runtime construction."
        )
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("dagformer_tau must be a finite positive number.")
    try:
        resolved = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("dagformer_tau must be a finite positive number.") from exc
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError("dagformer_tau must be a finite positive number.")
    return resolved


def require_resolved_dagformer_tau(value: object) -> float:
    """Return a resolved runtime temperature or fail closed."""
    return normalize_dagformer_tau(value)


def validate_dagformer_candidate_a(
    *,
    random_feature_rank: int,
    projection_seed: int,
    numerical_stabilizer: float,
    dagformer_tau: object,
    use_gumbel: bool,
    rb_order: int,
    use_edge_loss: bool,
    use_bn: bool,
    sat: int,
) -> None:
    """Reject any factorized runtime that drifts from Candidate A."""
    integer_values = {
        "random_feature_rank": random_feature_rank,
        "projection_seed": projection_seed,
        "rb_order": rb_order,
        "sat": sat,
    }
    malformed_integers = [
        name
        for name, value in integer_values.items()
        if isinstance(value, bool) or not isinstance(value, Integral)
    ]
    if malformed_integers:
        raise ValueError(
            "Factorized DAGformer Candidate A integer fields must be exact integers: "
            f"{malformed_integers}."
        )
    boolean_values = {
        "use_gumbel": use_gumbel,
        "use_edge_loss": use_edge_loss,
        "use_bn": use_bn,
    }
    malformed_booleans = [
        name for name, value in boolean_values.items() if not isinstance(value, bool)
    ]
    if malformed_booleans:
        raise ValueError(
            "Factorized DAGformer Candidate A boolean fields must be booleans: "
            f"{malformed_booleans}."
        )
    if isinstance(numerical_stabilizer, bool) or not isinstance(
        numerical_stabilizer,
        Real,
    ):
        raise ValueError(
            "Factorized DAGformer Candidate A numerical_stabilizer must be numeric."
        )
    observed = {
        "random_feature_rank": random_feature_rank,
        "projection_seed": projection_seed,
        "numerical_stabilizer": float(numerical_stabilizer),
        "dagformer_tau": require_resolved_dagformer_tau(dagformer_tau),
        "use_gumbel": use_gumbel,
        "rb_order": rb_order,
        "use_edge_loss": use_edge_loss,
        "use_bn": use_bn,
        "sat": sat,
    }
    expected = {
        "random_feature_rank": DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
        "projection_seed": DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
        "numerical_stabilizer": DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER,
        "dagformer_tau": DAGFORMER_CANDIDATE_A_TAU,
        "use_gumbel": DAGFORMER_CANDIDATE_A_USE_GUMBEL,
        "rb_order": DAGFORMER_CANDIDATE_A_RB_ORDER,
        "use_edge_loss": DAGFORMER_CANDIDATE_A_USE_EDGE_LOSS,
        "use_bn": DAGFORMER_CANDIDATE_A_USE_BN,
        "sat": DAGFORMER_CANDIDATE_A_SAT,
    }
    mismatches = {
        key: {"expected": expected[key], "observed": observed[key]}
        for key in expected
        if observed[key] != expected[key]
    }
    if mismatches:
        raise ValueError(
            "Factorized DAGformer is fixed to Candidate A; "
            f"contract mismatches={mismatches}."
        )


def dagformer_candidate_a_operator_contract(
    *,
    dagformer_tau: object,
    projection_manifest: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return the fixed canonical Candidate A operator identity."""
    validate_dagformer_candidate_a(
        random_feature_rank=DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
        projection_seed=DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
        numerical_stabilizer=DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER,
        dagformer_tau=dagformer_tau,
        use_gumbel=DAGFORMER_CANDIDATE_A_USE_GUMBEL,
        rb_order=DAGFORMER_CANDIDATE_A_RB_ORDER,
        use_edge_loss=DAGFORMER_CANDIDATE_A_USE_EDGE_LOSS,
        use_bn=DAGFORMER_CANDIDATE_A_USE_BN,
        sat=DAGFORMER_CANDIDATE_A_SAT,
    )
    contract = dagformer_operator_contract(
        attention_backend=DAGFORMER_ATTENTION_FACTORIZED,
        random_feature_rank=DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
        projection_seed=DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
        numerical_stabilizer=DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER,
        dagformer_tau=require_resolved_dagformer_tau(dagformer_tau),
        projection_manifest=projection_manifest,
    )
    contract.update(
        {
            "candidate": DAGFORMER_CANDIDATE_A,
            "use_gumbel": DAGFORMER_CANDIDATE_A_USE_GUMBEL,
            "rb_order": DAGFORMER_CANDIDATE_A_RB_ORDER,
            "use_edge_loss": DAGFORMER_CANDIDATE_A_USE_EDGE_LOSS,
            "use_bn": DAGFORMER_CANDIDATE_A_USE_BN,
            "sat": DAGFORMER_CANDIDATE_A_SAT,
        }
    )
    return contract


@dataclass(frozen=True)
class FactorizedAttentionPlan:
    """Linear-storage mask description for one flattened graph batch.

    ``graph_ptr`` describes contiguous flattened node ranges.
    For complete DAGs, the same offsets segment ``topological_order`` so every
    feature-map normalization and prefix statistic resets at graph boundaries.
    """

    graph_connectivity: str
    edge_index: Tensor
    topological_order: Tensor | None = None
    graph_ptr: Tensor | None = None

    def validate(self, *, num_nodes: int) -> None:
        """Validate shape, device, and mask invariants without expanding pairs."""
        if isinstance(num_nodes, bool) or not isinstance(num_nodes, Integral):
            raise ValueError("Factorized attention num_nodes must be an integer.")
        resolved_num_nodes = int(num_nodes)
        if resolved_num_nodes < 0:
            raise ValueError("Factorized attention num_nodes must be non-negative.")
        connectivity = normalize_graph_connectivity(self.graph_connectivity)
        if self.edge_index.ndim != 2 or int(self.edge_index.shape[0]) != 2:
            raise ValueError(
                "Factorized attention edge_index must have shape [2, E], "
                f"got {tuple(self.edge_index.shape)}."
            )
        if self.edge_index.dtype != torch.long:
            raise ValueError("Factorized attention edge_index must use torch.long.")
        if self.edge_index.numel():
            minimum = int(self.edge_index.min().item())
            maximum = int(self.edge_index.max().item())
            if minimum < 0 or maximum >= resolved_num_nodes:
                raise ValueError(
                    "Factorized attention edge_index references nodes outside "
                    f"[0, {resolved_num_nodes}), got min={minimum} max={maximum}."
                )
        if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
            if self.edge_index.numel() and bool(
                (self.edge_index[0] == self.edge_index[1]).any().item()
            ):
                raise ValueError(
                    "Observed factorized attention requires self-loop-free edge_index."
                )
            if self.topological_order is not None:
                raise ValueError(
                    "Observed factorized attention uses only sparse edge_index."
                )
        elif connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
            if int(self.edge_index.shape[1]) != 0:
                raise ValueError("No-edge factorized attention requires an empty edge_index.")
            if self.topological_order is not None:
                raise ValueError("No-edge factorized attention does not use an order.")
        elif connectivity != GRAPH_CONNECTIVITY_COMPLETE_DAG:
            raise AssertionError(f"Unhandled graph connectivity {connectivity!r}.")
        else:
            if int(self.edge_index.shape[1]) != 0:
                raise ValueError(
                    "Complete-DAG factorized attention must not carry materialized pairs."
                )
            if self.topological_order is None or self.graph_ptr is None:
                raise ValueError(
                    "Complete-DAG factorized attention requires topological_order and graph_ptr."
                )
            order = self.topological_order
            if order.ndim != 1 or int(order.numel()) != resolved_num_nodes:
                raise ValueError(
                    "Complete-DAG topological_order must contain every flattened node once, "
                    f"got shape {tuple(order.shape)} for {resolved_num_nodes} nodes."
                )
            if order.dtype != torch.long or order.device != self.edge_index.device:
                raise ValueError(
                    "Complete-DAG topological_order must be torch.long on the plan device."
                )
            if resolved_num_nodes > 0:
                expected = torch.arange(
                    resolved_num_nodes,
                    device=order.device,
                    dtype=torch.long,
                )
                if not torch.equal(torch.sort(order).values, expected):
                    raise ValueError(
                        "Complete-DAG topological_order must be a permutation of flattened nodes."
                    )
        graph_ptr = self.graph_ptr
        if graph_ptr is None:
            return
        if graph_ptr.dtype != torch.long or graph_ptr.device != self.edge_index.device:
            raise ValueError("Factorized graph_ptr must be torch.long on the plan device.")
        minimum_ptr_entries = 1 if resolved_num_nodes == 0 else 2
        if graph_ptr.ndim != 1 or int(graph_ptr.numel()) < minimum_ptr_entries:
            raise ValueError("Complete-DAG graph_ptr must have shape [num_graphs + 1].")
        if (
            int(graph_ptr[0].item()) != 0
            or int(graph_ptr[-1].item()) != resolved_num_nodes
        ):
            raise ValueError(
                "Factorized graph_ptr must start at zero and end at num_nodes."
            )
        if bool((graph_ptr[1:] < graph_ptr[:-1]).any().item()):
            raise ValueError("Factorized graph_ptr must be nondecreasing.")
        if connectivity == GRAPH_CONNECTIVITY_OBSERVED and self.edge_index.numel():
            boundaries = graph_ptr[1:]
            source_graph = torch.bucketize(
                self.edge_index[0],
                boundaries,
                right=True,
            )
            target_graph = torch.bucketize(
                self.edge_index[1],
                boundaries,
                right=True,
            )
            if not torch.equal(source_graph, target_graph):
                raise ValueError(
                    "Observed factorized attention must not contain cross-graph edges."
                )
        if connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG:
            assert self.topological_order is not None
            for start_tensor, end_tensor in zip(
                graph_ptr[:-1],
                graph_ptr[1:],
                strict=True,
            ):
                start = int(start_tensor.item())
                end = int(end_tensor.item())
                expected_segment = torch.arange(
                    start,
                    end,
                    device=graph_ptr.device,
                    dtype=torch.long,
                )
                observed_segment = torch.sort(
                    self.topological_order[start:end]
                ).values
                if not torch.equal(observed_segment, expected_segment):
                    raise ValueError(
                        "Each complete-DAG order segment must contain only its graph's nodes."
                    )


def repeat_factorized_attention_plan(
    *,
    graph_connectivity: str,
    edge_index: Tensor,
    topological_order: Tensor | None,
    num_nodes_per_graph: int,
    num_graphs: int,
    device: torch.device,
) -> FactorizedAttentionPlan:
    """Build one plan for a disconnected union of equal-size graph contexts."""
    connectivity = normalize_graph_connectivity(graph_connectivity)
    if (
        isinstance(num_nodes_per_graph, bool)
        or not isinstance(num_nodes_per_graph, Integral)
        or isinstance(num_graphs, bool)
        or not isinstance(num_graphs, Integral)
    ):
        raise ValueError("Graph and node counts must be integers.")
    resolved_nodes = int(num_nodes_per_graph)
    resolved_graphs = int(num_graphs)
    if resolved_nodes < 0 or resolved_graphs < 0:
        raise ValueError("Graph and node counts must be non-negative.")
    if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
        raise ValueError(
            "Base factorized edge_index must have shape [2, E], "
            f"got {tuple(edge_index.shape)}."
        )
    if edge_index.dtype != torch.long:
        raise ValueError("Base factorized edge_index must use torch.long.")
    base_edges = edge_index.to(device=device)
    if base_edges.numel():
        minimum = int(base_edges.min().item())
        maximum = int(base_edges.max().item())
        if minimum < 0 or maximum >= resolved_nodes:
            raise ValueError(
                "Base factorized edge_index references nodes outside "
                f"[0, {resolved_nodes}), got min={minimum} max={maximum}."
            )
    if connectivity != GRAPH_CONNECTIVITY_COMPLETE_DAG and topological_order is not None:
        raise ValueError(
            "Observed and no-edge factorized plans do not use a topological order."
        )
    if connectivity in {
        GRAPH_CONNECTIVITY_NO_EDGES,
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
    } and int(base_edges.shape[1]) != 0:
        raise ValueError(
            f"{connectivity} factorized plans require an empty base edge_index."
        )
    if connectivity == GRAPH_CONNECTIVITY_OBSERVED and base_edges.numel():
        base_edges = base_edges[:, base_edges[0] != base_edges[1]]
    graph_ptr = torch.arange(
        resolved_graphs + 1,
        device=device,
        dtype=torch.long,
    ) * resolved_nodes
    if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        FactorizedAttentionPlan(
            connectivity,
            base_edges,
            graph_ptr=torch.tensor(
                [0, resolved_nodes],
                device=device,
                dtype=torch.long,
            ),
        ).validate(num_nodes=resolved_nodes)
        if resolved_graphs == 0 or int(base_edges.shape[1]) == 0:
            repeated_edges = base_edges.new_empty((2, 0))
        else:
            offsets = (
                torch.arange(resolved_graphs, device=device, dtype=torch.long)
                * resolved_nodes
            ).view(resolved_graphs, 1, 1)
            repeated_edges = (
                base_edges.unsqueeze(0) + offsets
            ).permute(1, 0, 2).reshape(2, -1)
        plan = FactorizedAttentionPlan(
            connectivity,
            repeated_edges,
            graph_ptr=graph_ptr,
        )
    elif connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        plan = FactorizedAttentionPlan(
            connectivity,
            base_edges.new_empty((2, 0)),
            graph_ptr=graph_ptr,
        )
    else:
        if topological_order is None:
            raise ValueError(
                "Complete-DAG factorized attention requires a base topological order."
            )
        if topological_order.dtype != torch.long or topological_order.ndim != 1:
            raise ValueError(
                "Base topological order must be one-dimensional torch.long."
            )
        base_order = topological_order.to(device=device)
        if int(base_order.numel()) != resolved_nodes:
            raise ValueError(
                "Base topological order length must match num_nodes_per_graph, "
                f"got {int(base_order.numel())} vs {resolved_nodes}."
            )
        FactorizedAttentionPlan(
            connectivity,
            base_edges.new_empty((2, 0)),
            topological_order=base_order,
            graph_ptr=torch.tensor(
                [0, resolved_nodes],
                device=device,
                dtype=torch.long,
            ),
        ).validate(num_nodes=resolved_nodes)
        if resolved_graphs == 0:
            order = base_order.new_empty((0,))
        else:
            offsets = (
                torch.arange(resolved_graphs, device=device, dtype=torch.long)
                * resolved_nodes
            ).view(resolved_graphs, 1)
            order = (base_order.unsqueeze(0) + offsets).reshape(-1)
        plan = FactorizedAttentionPlan(
            connectivity,
            base_edges.new_empty((2, 0)),
            topological_order=order,
            graph_ptr=graph_ptr,
        )
    plan.validate(num_nodes=resolved_nodes * resolved_graphs)
    return plan


def _softmax_key_projection_terms(
    data: Tensor,
    projection_matrix: Tensor,
) -> tuple[Tensor, Tensor, float]:
    """Return the projected and diagonal terms in the pinned DAGformer key map."""
    if data.ndim != 4:
        raise ValueError(
            "DAGformer random-feature input must have shape [B, N, H, D], "
            f"got {tuple(data.shape)}."
        )
    if projection_matrix.ndim != 2:
        raise ValueError(
            "DAGformer projection matrix must have shape [M, D], "
            f"got {tuple(projection_matrix.shape)}."
        )
    feature_dim = int(data.shape[-1])
    feature_rank = int(projection_matrix.shape[0])
    if feature_dim <= 0 or feature_rank <= 0:
        raise ValueError("DAGformer random-feature dimensions must be positive.")
    if int(projection_matrix.shape[1]) != feature_dim:
        raise ValueError(
            "DAGformer projection width must match the query/key width, "
            f"got {int(projection_matrix.shape[1])} vs {feature_dim}."
        )
    feature_dtype = (
        torch.float32
        if data.dtype in {torch.float16, torch.bfloat16}
        else data.dtype
    )
    working_data = data.to(dtype=feature_dtype)
    working_projection = projection_matrix.to(
        device=data.device,
        dtype=feature_dtype,
    )
    data_normalizer = float(
        (
            1.0
            / torch.sqrt(
                torch.sqrt(torch.tensor(feature_dim, dtype=torch.float32))
            )
        ).item()
    )
    rank_normalizer = float(
        (1.0 / torch.sqrt(torch.tensor(feature_rank, dtype=torch.float32))).item()
    )
    normalized_data = working_data * data_normalizer
    projected = torch.einsum(
        "bnhd,md->bnhm",
        normalized_data,
        working_projection,
    )
    diagonal = normalized_data.square().sum(dim=-1, keepdim=True) / 2.0
    return projected, diagonal, rank_normalizer


def pool_softmax_key_transformation(
    data: Tensor,
    projection_matrix: Tensor,
    numerical_stabilizer: float,
) -> Tensor:
    """Apply the pinned key map to one nonempty key pool per batch graph.

    The maximum is taken over participating nodes and random features, remains
    separate per attention head, and stays attached to autograd exactly as in
    the pinned upstream implementation.
    """
    if isinstance(numerical_stabilizer, bool) or not isinstance(
        numerical_stabilizer,
        Real,
    ):
        raise ValueError(
            "DAGformer factorized numerical_stabilizer must be finite and non-negative."
        )
    stabilizer = float(numerical_stabilizer)
    if not math.isfinite(stabilizer) or stabilizer < 0.0:
        raise ValueError(
            "DAGformer factorized numerical_stabilizer must be finite and non-negative."
        )
    projected, diagonal, rank_normalizer = _softmax_key_projection_terms(
        data,
        projection_matrix,
    )
    if int(projected.shape[1]) == 0:
        raise ValueError("DAGformer key feature transformation requires a nonempty pool.")
    pool_maximum = projected.max(dim=-1, keepdim=True).values.max(
        dim=1,
        keepdim=True,
    ).values
    return rank_normalizer * (
        torch.exp(projected - diagonal - pool_maximum) + stabilizer
    )


def _first_source_pool_maximum(
    projected_keys: Tensor,
    source_index: Tensor,
    destination_index: Tensor,
    *,
    num_nodes: int,
) -> Tensor:
    """Return attached per-destination/head maxima with canonical tie selection."""
    num_heads = int(projected_keys.shape[1])
    source_maxima = projected_keys.max(dim=-1).values
    edge_maxima = source_maxima.index_select(0, source_index)
    destination_indices = destination_index.view(-1, 1).expand(-1, num_heads)
    # The scatter pass identifies each argmax. The maximum used by the feature
    # map is gathered from ``source_maxima`` below, so it remains in autograd.
    selection_maxima = projected_keys.new_full(
        (int(num_nodes), num_heads),
        -torch.inf,
    ).scatter_reduce(
        0,
        destination_indices,
        edge_maxima,
        reduce="amax",
        include_self=True,
    )
    expanded_sources = source_index.view(-1, 1).expand(-1, num_heads)
    source_sentinel = int(num_nodes)
    candidate_sources = torch.where(
        edge_maxima == selection_maxima.index_select(0, destination_index),
        expanded_sources,
        torch.full_like(expanded_sources, source_sentinel),
    )
    selected_sources = torch.full(
        (int(num_nodes), num_heads),
        source_sentinel,
        device=source_index.device,
        dtype=torch.long,
    ).scatter_reduce(
        0,
        destination_indices,
        candidate_sources,
        reduce="amin",
        include_self=True,
    )
    safe_sources = selected_sources.clamp_max(max(int(num_nodes) - 1, 0))
    head_index = torch.arange(
        num_heads,
        device=source_index.device,
        dtype=torch.long,
    ).view(1, num_heads).expand(int(num_nodes), -1)
    attached_maxima = source_maxima[safe_sources, head_index]
    return torch.where(
        selected_sources < source_sentinel,
        attached_maxima,
        torch.full_like(attached_maxima, -torch.inf),
    )


def _observed_pool_attention(
    query_features: Tensor,
    projected_keys: Tensor,
    key_diagonal: Tensor,
    values: Tensor,
    *,
    edge_index: Tensor,
    rank_normalizer: float,
    numerical_stabilizer: float,
) -> Tensor:
    """Reduce observed source pools after a differentiable maximum pass."""
    num_nodes, num_heads, value_dim = map(int, values.shape)
    source_index, destination_index = edge_index
    pool_maxima = _first_source_pool_maximum(
        projected_keys,
        source_index,
        destination_index,
        num_nodes=num_nodes,
    )
    selected_projected = projected_keys.index_select(0, source_index)
    selected_diagonal = key_diagonal.index_select(0, source_index)
    selected_maxima = pool_maxima.index_select(0, destination_index).unsqueeze(-1)
    selected_key_features = rank_normalizer * (
        torch.exp(selected_projected - selected_diagonal - selected_maxima)
        + numerical_stabilizer
    )
    edge_weights = torch.einsum(
        "ehm,ehm->eh",
        query_features.index_select(0, destination_index),
        selected_key_features,
    )
    numerator = values.new_zeros((num_nodes, num_heads, value_dim)).index_add(
        0,
        destination_index,
        edge_weights.unsqueeze(-1) * values.index_select(0, source_index),
    )
    denominator = values.new_zeros((num_nodes, num_heads)).index_add(
        0,
        destination_index,
        edge_weights,
    ).unsqueeze(-1)
    has_predecessor = torch.zeros(
        (num_nodes,),
        device=values.device,
        dtype=torch.bool,
    )
    has_predecessor.index_fill_(0, torch.unique(destination_index), True)
    predecessor_mask = has_predecessor.view(num_nodes, 1, 1)
    safe_denominator = torch.where(
        predecessor_mask,
        denominator,
        torch.ones_like(denominator),
    )
    normalized = numerator / safe_denominator
    return torch.where(
        predecessor_mask,
        normalized,
        torch.zeros_like(normalized),
    )


def _observed_attention_with_exact_singletons(
    scaled_query: Tensor,
    scaled_key: Tensor,
    values: Tensor,
    *,
    edge_index: Tensor,
    projection_matrix: Tensor,
    query_feature_map: QueryFeatureMap,
    numerical_stabilizer: float,
) -> Tensor:
    """Evaluate observed pools without numerically approximating singleton identity."""
    num_nodes = int(values.shape[0])
    source_index, destination_index = edge_index
    predecessor_counts = torch.zeros(
        (num_nodes,),
        device=edge_index.device,
        dtype=torch.long,
    ).index_add(
        0,
        destination_index,
        torch.ones_like(destination_index),
    )
    output = _strict_zero_with_zero_gradients(
        values,
        scaled_query,
        scaled_key,
    )
    exact_singletons = numerical_stabilizer > 0.0
    if exact_singletons:
        singleton_edge_mask = predecessor_counts.index_select(
            0,
            destination_index,
        ) == 1
        singleton_destinations = destination_index[singleton_edge_mask]
        singleton_sources = source_index[singleton_edge_mask]
        if int(singleton_destinations.numel()) > 0:
            output = output.index_copy(
                0,
                singleton_destinations,
                values.index_select(0, singleton_sources),
            )
        computed_edge_mask = ~singleton_edge_mask
        computed_destination_mask = predecessor_counts > 1
    else:
        computed_edge_mask = torch.ones_like(destination_index, dtype=torch.bool)
        computed_destination_mask = predecessor_counts > 0
    if not bool(computed_edge_mask.any().item()):
        return output

    computed_edges = edge_index[:, computed_edge_mask]
    computed_sources, computed_destinations = computed_edges
    query_nodes = torch.unique(computed_destinations, sorted=True)
    key_nodes = torch.unique(computed_sources, sorted=True)
    selected_query_features = query_feature_map(
        scaled_query.index_select(0, query_nodes).unsqueeze(0),
        True,
        projection_matrix,
        numerical_stabilizer,
    ).squeeze(0)
    selected_projected_keys, selected_key_diagonal, rank_normalizer = (
        _softmax_key_projection_terms(
            scaled_key.index_select(0, key_nodes).unsqueeze(0),
            projection_matrix,
        )
    )
    selected_projected_keys = selected_projected_keys.squeeze(0)
    selected_key_diagonal = selected_key_diagonal.squeeze(0)
    query_features = selected_query_features.new_zeros(
        (num_nodes, *selected_query_features.shape[1:])
    ).index_copy(0, query_nodes, selected_query_features)
    projected_keys = selected_projected_keys.new_zeros(
        (num_nodes, *selected_projected_keys.shape[1:])
    ).index_copy(0, key_nodes, selected_projected_keys)
    key_diagonal = selected_key_diagonal.new_zeros(
        (num_nodes, *selected_key_diagonal.shape[1:])
    ).index_copy(0, key_nodes, selected_key_diagonal)
    computed_output = _observed_pool_attention(
        query_features,
        projected_keys,
        key_diagonal,
        values,
        edge_index=computed_edges,
        rank_normalizer=rank_normalizer,
        numerical_stabilizer=numerical_stabilizer,
    )
    return torch.where(
        computed_destination_mask.view(num_nodes, 1, 1),
        computed_output,
        output,
    )


def _canonical_complete_key_feature_maximum(projected_keys: Tensor) -> Tensor:
    """Select the lowest random-feature index when complete-prefix maxima tie."""
    return projected_keys.max(dim=-1, keepdim=True).values


def _canonical_running_pool_maximum(
    current_maximum: Tensor,
    current_source_index: Tensor,
    running_maximum: Tensor | None,
    running_source_index: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Update an attached maximum with the canonical lowest-source tie policy."""
    if running_maximum is None:
        return current_maximum, current_source_index
    if running_source_index is None:
        raise ValueError("A running maximum requires its source index.")
    replace_maximum = torch.logical_or(
        current_maximum > running_maximum,
        torch.logical_and(
            current_maximum == running_maximum,
            current_source_index < running_source_index,
        ),
    )
    return (
        torch.where(replace_maximum, current_maximum, running_maximum),
        torch.where(replace_maximum, current_source_index, running_source_index),
    )


class _IsolatedEmptyPrefixStack(torch.autograd.Function):
    """Keep an unused nonempty-prefix branch out of empty-prefix backward."""

    @staticmethod
    def forward(
        ctx: object,
        empty_prefix: Tensor,
        nonempty_prefixes: Tensor,
    ) -> Tensor:
        del ctx
        return torch.cat((empty_prefix.unsqueeze(1), nonempty_prefixes), dim=1)

    @staticmethod
    def backward(
        ctx: object,
        output_gradient: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        del ctx
        empty_gradient = output_gradient[:, 0]
        nonempty_gradient = output_gradient[:, 1:]
        has_nonempty_gradient = bool(
            torch.count_nonzero(nonempty_gradient)
            .detach()
            .to(device="cpu")
            .item()
        )
        return (
            empty_gradient,
            nonempty_gradient if has_nonempty_gradient else None,
        )


def _streamed_exclusive_prefix_attention(
    ordered_queries: Tensor,
    ordered_projected_keys: Tensor,
    ordered_key_diagonal: Tensor,
    ordered_values: Tensor,
    *,
    ordered_raw_queries: Tensor,
    ordered_raw_keys: Tensor,
    ordered_source_indices: Tensor,
    rank_normalizer: float,
    numerical_stabilizer: float,
) -> Tensor:
    """Evaluate equal-length exclusive prefixes with stable running statistics.

    When a prefix maximum increases, only exponential statistics are rescaled.
    The additive-epsilon count and value sum remain in the upstream scale.
    Every exponential argument is nonpositive, so the recurrence cannot
    overflow even when projected-key maxima increase sharply.
    """
    num_graphs, nodes_per_graph, num_heads, feature_rank = map(
        int,
        ordered_projected_keys.shape,
    )
    value_dim = int(ordered_values.shape[-1])
    running_maximum: Tensor | None = None
    running_source_index: Tensor | None = None
    exponential_key_sum = ordered_projected_keys.new_zeros(
        (num_graphs, num_heads, feature_rank)
    )
    exponential_key_value_sum = ordered_projected_keys.new_zeros(
        (num_graphs, num_heads, feature_rank, value_dim)
    )
    value_sum = ordered_values.new_zeros((num_graphs, num_heads, value_dim))
    outputs: list[Tensor] = []
    for position in range(nodes_per_graph):
        current_query = ordered_queries[:, position]
        current_projected = ordered_projected_keys[:, position]
        current_diagonal = ordered_key_diagonal[:, position]
        current_value = ordered_values[:, position]
        current_source_index = ordered_source_indices[:, position].reshape(
            num_graphs,
            1,
            1,
        )
        if position == 0:
            outputs.append(
                _strict_zero_with_zero_gradients(
                    current_value,
                    ordered_raw_queries[:, position],
                    ordered_raw_keys[:, position],
                )
            )
        # Zero epsilon can leave upstream's singleton quotient undefined after
        # underflow, so only the positive-epsilon contract uses the identity.
        elif position == 1 and numerical_stabilizer > 0.0:
            outputs.append(
                ordered_values[:, 0]
                + _strict_zero_with_zero_gradients(
                    current_value,
                    ordered_raw_queries[:, position],
                    ordered_raw_keys[:, 0],
                )
            )
        else:
            key_sum = rank_normalizer * (
                exponential_key_sum
                + numerical_stabilizer * float(position)
            )
            key_value_sum = rank_normalizer * (
                exponential_key_value_sum
                + numerical_stabilizer * value_sum.unsqueeze(-2)
            )
            numerator = torch.einsum(
                "ghm,ghmd->ghd",
                current_query,
                key_value_sum,
            )
            denominator = torch.einsum(
                "ghm,ghm->gh",
                current_query,
                key_sum,
            ).unsqueeze(-1)
            outputs.append(numerator / denominator)

        current_maximum = _canonical_complete_key_feature_maximum(
            current_projected
        )
        updated_maximum, updated_source_index = _canonical_running_pool_maximum(
            current_maximum,
            current_source_index,
            running_maximum,
            running_source_index,
        )
        if running_maximum is not None:
            rescaling = torch.exp(running_maximum - updated_maximum)
            exponential_key_sum = exponential_key_sum * rescaling
            exponential_key_value_sum = (
                exponential_key_value_sum * rescaling.unsqueeze(-1)
            )
        current_exponential = torch.exp(
            current_projected - current_diagonal - updated_maximum
        )
        exponential_key_sum = exponential_key_sum + current_exponential
        exponential_key_value_sum = exponential_key_value_sum + (
            current_exponential.unsqueeze(-1) * current_value.unsqueeze(-2)
        )
        value_sum = value_sum + current_value
        running_maximum = updated_maximum
        running_source_index = updated_source_index
    if not outputs:
        return ordered_values.new_zeros(
            (num_graphs, 0, num_heads, value_dim)
        )
    if len(outputs) == 1:
        return outputs[0].unsqueeze(1)
    stack_shape = (
        num_graphs,
        nodes_per_graph - 1,
        num_heads,
        value_dim,
    )
    output_bytes = sum(
        int(output.numel()) * int(output.element_size()) for output in outputs
    )
    profile_mark(
        "factorized complete dag prefix pre-stack",
        ordered_queries,
        ordered_projected_keys,
        ordered_key_diagonal,
        ordered_values,
        exponential_key_sum,
        exponential_key_value_sum,
        value_sum,
        outputs[0],
        outputs[-1],
        num_graphs=num_graphs,
        nodes_per_graph=nodes_per_graph,
        num_heads=num_heads,
        feature_rank=feature_rank,
        value_dim=value_dim,
        output_count=len(outputs),
        output_bytes=output_bytes,
        stack_shape=stack_shape,
        stack_numel=math.prod(stack_shape),
        stack_bytes=(
            math.prod(stack_shape) * int(ordered_values.element_size())
        ),
    )
    with profiled_stage(
        "factorized complete dag prefix stack",
        ordered_values,
        outputs[0],
        outputs[-1],
        fields={
            "output_count": len(outputs),
            "output_bytes": output_bytes,
            "stack_shape": stack_shape,
            "stack_bytes": (
                math.prod(stack_shape) * int(ordered_values.element_size())
            ),
        },
    ):
        nonempty_prefixes = torch.stack(outputs[1:], dim=1)
    return _IsolatedEmptyPrefixStack.apply(
        outputs[0],
        nonempty_prefixes,
    )


def _complete_dag_pool_attention(
    query_features: Tensor,
    projected_keys: Tensor,
    key_diagonal: Tensor,
    values: Tensor,
    *,
    raw_queries: Tensor,
    raw_keys: Tensor,
    topological_order: Tensor,
    graph_ptr: Tensor,
    rank_normalizer: float,
    numerical_stabilizer: float,
) -> Tensor:
    """Run graph-local exclusive prefixes without materializing predecessor pairs."""
    num_nodes, num_heads, value_dim = map(int, values.shape)
    num_graphs = int(graph_ptr.numel()) - 1
    lengths = graph_ptr[1:] - graph_ptr[:-1]
    ordered_outputs: list[Tensor] = []
    if num_graphs > 0 and bool((lengths == lengths[0]).all().item()):
        nodes_per_graph = int(lengths[0].item())
        order_matrix = topological_order.reshape(num_graphs, nodes_per_graph)
        flat_order = order_matrix.reshape(-1)
        with profiled_stage(
            "factorized complete dag order tensors",
            query_features,
            projected_keys,
            key_diagonal,
            values,
            raw_queries,
            raw_keys,
            flat_order,
            fields={
                "num_graphs": num_graphs,
                "nodes_per_graph": nodes_per_graph,
                "num_heads": num_heads,
                "value_dim": value_dim,
                "feature_rank": int(query_features.shape[-1]),
            },
        ):
            ordered_queries = query_features.index_select(0, flat_order).reshape(
                num_graphs,
                nodes_per_graph,
                num_heads,
                -1,
            )
            ordered_projected_keys = projected_keys.index_select(
                0, flat_order
            ).reshape(
                num_graphs,
                nodes_per_graph,
                num_heads,
                -1,
            )
            ordered_key_diagonal = key_diagonal.index_select(
                0, flat_order
            ).reshape(
                num_graphs,
                nodes_per_graph,
                num_heads,
                1,
            )
            ordered_values = values.index_select(0, flat_order).reshape(
                num_graphs,
                nodes_per_graph,
                num_heads,
                value_dim,
            )
            ordered_raw_queries = raw_queries.index_select(
                0, flat_order
            ).reshape(num_graphs, nodes_per_graph, num_heads, -1)
            ordered_raw_keys = raw_keys.index_select(0, flat_order).reshape(
                num_graphs, nodes_per_graph, num_heads, -1
            )
        profile_mark(
            "factorized complete dag ordered tensors",
            ordered_queries,
            ordered_projected_keys,
            ordered_key_diagonal,
            ordered_values,
            ordered_raw_queries,
            ordered_raw_keys,
            num_graphs=num_graphs,
            nodes_per_graph=nodes_per_graph,
            num_heads=num_heads,
            value_dim=value_dim,
            feature_rank=int(ordered_queries.shape[-1]),
        )
        ordered_output = _streamed_exclusive_prefix_attention(
            ordered_queries,
            ordered_projected_keys,
            ordered_key_diagonal,
            ordered_values,
            ordered_raw_queries=ordered_raw_queries,
            ordered_raw_keys=ordered_raw_keys,
            ordered_source_indices=order_matrix,
            rank_normalizer=rank_normalizer,
            numerical_stabilizer=numerical_stabilizer,
        )
        ordered_outputs.append(
            ordered_output.reshape(num_nodes, num_heads, value_dim)
        )
        del (
            ordered_output,
            ordered_queries,
            ordered_projected_keys,
            ordered_key_diagonal,
            ordered_values,
            ordered_raw_queries,
            ordered_raw_keys,
        )
        profile_mark(
            "factorized complete dag ordered inputs released",
            ordered_outputs[-1],
            num_graphs=num_graphs,
            nodes_per_graph=nodes_per_graph,
            num_heads=num_heads,
            value_dim=value_dim,
        )
    else:
        for start_tensor, end_tensor in zip(
            graph_ptr[:-1],
            graph_ptr[1:],
            strict=True,
        ):
            start = int(start_tensor.item())
            end = int(end_tensor.item())
            if end <= start:
                continue
            segment_order = topological_order[start:end]
            segment_length = end - start
            ordered_outputs.append(
                _streamed_exclusive_prefix_attention(
                    query_features.index_select(0, segment_order).reshape(
                        1,
                        segment_length,
                        num_heads,
                        -1,
                    ),
                    projected_keys.index_select(0, segment_order).reshape(
                        1,
                        segment_length,
                        num_heads,
                        -1,
                    ),
                    key_diagonal.index_select(0, segment_order).reshape(
                        1,
                        segment_length,
                        num_heads,
                        1,
                    ),
                    values.index_select(0, segment_order).reshape(
                        1,
                        segment_length,
                        num_heads,
                        value_dim,
                    ),
                    ordered_raw_queries=raw_queries.index_select(
                        0,
                        segment_order,
                    ).reshape(1, segment_length, num_heads, -1),
                    ordered_raw_keys=raw_keys.index_select(
                        0,
                        segment_order,
                    ).reshape(1, segment_length, num_heads, -1),
                    ordered_source_indices=segment_order.reshape(1, segment_length),
                    rank_normalizer=rank_normalizer,
                    numerical_stabilizer=numerical_stabilizer,
                ).squeeze(0)
            )
    if not ordered_outputs:
        return (query_features.sum(dim=-1, keepdim=True) + values) * 0.0
    with profiled_stage(
        "factorized complete dag output reorder",
        *ordered_outputs,
        topological_order,
        fields={
            "ordered_output_count": len(ordered_outputs),
            "num_nodes": num_nodes,
            "num_heads": num_heads,
            "value_dim": value_dim,
        },
    ):
        return values.new_zeros(values.shape).index_copy(
            0,
            topological_order,
            torch.cat(ordered_outputs, dim=0),
        )


def _strict_zero_with_zero_gradients(*values: Tensor) -> Tensor:
    """Return finite zeros while retaining zero gradients without reading values."""
    if not values:
        raise ValueError("At least one tensor is required for a strict zero result.")
    zero_dependency = values[0].new_zeros(())
    for value in values:
        zero_dependency = zero_dependency + value.reshape(-1)[:0].sum()
    return torch.zeros_like(values[0]) + zero_dependency


QueryFeatureMap = Callable[[Tensor, bool, Tensor, float], Tensor]


def factorized_graph_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    plan: FactorizedAttentionPlan,
    projection_matrix: Tensor,
    query_feature_map: QueryFeatureMap,
    tau: float,
    numerical_stabilizer: float,
) -> Tensor:
    """Apply one mask-aware factorized attention reduction.

    The optimized result is exact for the supplied feature-map kernel.
    It is not expected to equal the quadratic backend's dot-product softmax.
    """
    if query.ndim != 3 or key.shape != query.shape or value.shape != query.shape:
        raise ValueError(
            "Factorized graph attention expects matching query/key/value shapes [N, H, D], "
            f"got {tuple(query.shape)}, {tuple(key.shape)}, and {tuple(value.shape)}."
        )
    if not all(tensor.is_floating_point() for tensor in (query, key, value)):
        raise ValueError("Factorized graph attention requires floating-point inputs.")
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError("Factorized query, key, and value must share one dtype.")
    if query.device != key.device or query.device != value.device:
        raise ValueError("Factorized query, key, and value must share one device.")
    num_nodes = int(value.shape[0])
    plan.validate(num_nodes=num_nodes)
    if plan.edge_index.device != query.device:
        raise ValueError("Factorized attention plan and inputs must share one device.")
    resolved_tau = require_resolved_dagformer_tau(tau)
    if isinstance(numerical_stabilizer, bool) or not isinstance(
        numerical_stabilizer,
        Real,
    ):
        raise ValueError(
            "Factorized attention numerical_stabilizer must be finite and non-negative."
        )
    stabilizer = float(numerical_stabilizer)
    if not math.isfinite(stabilizer) or stabilizer < 0.0:
        raise ValueError(
            "Factorized attention numerical_stabilizer must be finite and non-negative."
        )
    connectivity = normalize_graph_connectivity(plan.graph_connectivity)
    if connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        return _strict_zero_with_zero_gradients(query, key, value)
    with torch.autocast(device_type=query.device.type, enabled=False):
        accumulation_dtype = (
            torch.float32
            if value.dtype in {torch.float16, torch.bfloat16}
            else value.dtype
        )
        projection = projection_matrix.to(
            device=query.device,
            dtype=accumulation_dtype,
        )
        tau_scale = math.sqrt(resolved_tau)
        scaled_query = query.to(dtype=accumulation_dtype) / tau_scale
        scaled_key = key.to(dtype=accumulation_dtype) / tau_scale
        accumulation_values = value.to(dtype=accumulation_dtype)
        profile_mark(
            "factorized attention scaled inputs",
            query,
            key,
            value,
            scaled_query,
            scaled_key,
            accumulation_values,
            graph_connectivity=connectivity,
            num_nodes=num_nodes,
            num_heads=int(value.shape[1]),
            value_dim=int(value.shape[2]),
            accumulation_dtype=str(accumulation_dtype),
        )
        if connectivity == GRAPH_CONNECTIVITY_OBSERVED:
            output = _observed_attention_with_exact_singletons(
                scaled_query,
                scaled_key,
                accumulation_values,
                edge_index=plan.edge_index,
                projection_matrix=projection,
                query_feature_map=query_feature_map,
                numerical_stabilizer=stabilizer,
            )
            return output.to(dtype=value.dtype)
        query_features = query_feature_map(
            scaled_query.unsqueeze(0),
            True,
            projection,
            stabilizer,
        ).squeeze(0)
        projected_keys, key_diagonal, rank_normalizer = (
            _softmax_key_projection_terms(
                scaled_key.unsqueeze(0),
                projection,
            )
        )
        projected_keys = projected_keys.squeeze(0)
        key_diagonal = key_diagonal.squeeze(0)
        if query_features.ndim != 3 or projected_keys.shape != query_features.shape:
            raise RuntimeError(
                "DAGformer query features and projected keys must have matching "
                "shape [N, H, M]."
            )
        accumulation_queries = query_features.to(dtype=accumulation_dtype)
        accumulation_projected_keys = projected_keys.to(dtype=accumulation_dtype)
        accumulation_key_diagonal = key_diagonal.to(dtype=accumulation_dtype)
        profile_mark(
            "factorized attention rank state",
            query_features,
            projected_keys,
            key_diagonal,
            accumulation_queries,
            accumulation_projected_keys,
            accumulation_key_diagonal,
            graph_connectivity=connectivity,
            num_nodes=num_nodes,
            num_heads=int(value.shape[1]),
            value_dim=int(value.shape[2]),
            feature_rank=int(query_features.shape[-1]),
        )
        if connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG:
            assert plan.topological_order is not None
            assert plan.graph_ptr is not None
            output = _complete_dag_pool_attention(
                accumulation_queries,
                accumulation_projected_keys,
                accumulation_key_diagonal,
                accumulation_values,
                raw_queries=scaled_query,
                raw_keys=scaled_key,
                topological_order=plan.topological_order,
                graph_ptr=plan.graph_ptr,
                rank_normalizer=rank_normalizer,
                numerical_stabilizer=stabilizer,
            )
        else:
            raise AssertionError(f"Unhandled graph connectivity {connectivity!r}.")
        return output.to(dtype=value.dtype)


__all__ = [
    "DAGFORMER_ATTENTION_BACKENDS",
    "DAGFORMER_ATTENTION_FACTORIZED",
    "DAGFORMER_ATTENTION_QUADRATIC",
    "DAGFORMER_CANDIDATE_A",
    "DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER",
    "DAGFORMER_CANDIDATE_A_PROJECTION_SEED",
    "DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK",
    "DAGFORMER_CANDIDATE_A_TAU",
    "DAGFORMER_CANDIDATE_A_RB_ORDER",
    "DAGFORMER_CANDIDATE_A_SAT",
    "DAGFORMER_CANDIDATE_A_TAU_STATUS",
    "DAGFORMER_CANDIDATE_A_USE_BN",
    "DAGFORMER_CANDIDATE_A_USE_EDGE_LOSS",
    "DAGFORMER_CANDIDATE_A_USE_GUMBEL",
    "DAGFORMER_FACTORIZED_MASK_PLAN_VERSION",
    "DAGFORMER_FACTORIZED_OPERATOR_CONTRACT_VERSION",
    "DAGFORMER_FACTORIZED_TEMPERATURE_FIDELITY_STATUS",
    "DAGFORMER_QUADRATIC_OPERATOR_CONTRACT_VERSION",
    "DAGFORMER_UPSTREAM_COMMIT",
    "FactorizedAttentionPlan",
    "dagformer_candidate_a_operator_contract",
    "dagformer_operator_contract",
    "factorized_graph_attention",
    "normalize_dagformer_attention_backend",
    "normalize_dagformer_tau",
    "pool_softmax_key_transformation",
    "repeat_factorized_attention_plan",
    "require_resolved_dagformer_tau",
    "validate_dagformer_candidate_a",
]
