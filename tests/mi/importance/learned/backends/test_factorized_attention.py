import ast
import json
import math
from pathlib import Path
import weakref

import pytest
import torch

from mi.graphs.connectivity_controls import (
    GRAPH_CONNECTIVITY_COMPLETE_DAG,
    GRAPH_CONNECTIVITY_NO_EDGES,
    GRAPH_CONNECTIVITY_OBSERVED,
)
from mi.graphs.structural_heterograph import RELATION_NEXT_EDGE
from mi.importance.learned.backends.dagformer_adapter import (
    DAGformerConfig,
    HeterographRelationMessagePassingLayer,
    _ISOLATED_DAGFORMER_MODULES,
    _accumulate_relation_projection_messages,
    _load_dagformer_class,
    _patch_dagformer_factorized_convs,
)
from mi.importance.learned.backends.factorized_attention import (
    DAGFORMER_FACTORIZED_OPERATOR_CONTRACT_VERSION,
    DAGFORMER_QUADRATIC_OPERATOR_CONTRACT_VERSION,
    DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER,
    DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
    DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
    DAGFORMER_CANDIDATE_A_RB_ORDER,
    DAGFORMER_CANDIDATE_A_TAU,
    FactorizedAttentionPlan,
    _canonical_complete_key_feature_maximum,
    _canonical_running_pool_maximum,
    _first_source_pool_maximum,
    dagformer_operator_contract,
    factorized_graph_attention,
    normalize_dagformer_tau,
    pool_softmax_key_transformation,
    repeat_factorized_attention_plan,
)


_FACTORIZED_FIDELITY_DEVICES = (
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=(
            pytest.mark.gpu,
            pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="CUDA is required",
            ),
        ),
    ),
)
_FACTORIZED_TEMPERATURE_TEST_VALUE = 0.5


def _candidate_a_config_kwargs(
    *, dagformer_tau: float = DAGFORMER_CANDIDATE_A_TAU
) -> dict[str, object]:
    return {
        "attention_backend": "factorized",
        "nb_random_features": DAGFORMER_CANDIDATE_A_RANDOM_FEATURE_RANK,
        "factorized_projection_seed": DAGFORMER_CANDIDATE_A_PROJECTION_SEED,
        "factorized_numerical_stabilizer": (
            DAGFORMER_CANDIDATE_A_NUMERICAL_STABILIZER
        ),
        "tau": dagformer_tau,
        "use_gumbel": False,
        "rb_order": DAGFORMER_CANDIDATE_A_RB_ORDER,
        "use_edge_loss": False,
        "use_bn": True,
        "sat": 0,
    }


@pytest.fixture(params=_FACTORIZED_FIDELITY_DEVICES)
def factorized_fidelity_device(request: pytest.FixtureRequest):
    """Provide CPU and strict-float32 CUDA devices for fidelity properties."""
    if request.param == "cpu":
        yield torch.device("cpu")
        return

    device = torch.device("cuda", torch.cuda.current_device())
    previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    previous_precision = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield device
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul_tf32
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32
        torch.set_float32_matmul_precision(previous_precision)


def test_every_factorized_cuda_skip_guard_has_gpu_marker() -> None:
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    missing: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if ast.unparse(node.func) != "pytest.mark.skipif":
            continue
        rendered_skip = ast.unparse(node)
        if "cuda" not in rendered_skip.lower():
            continue
        ancestor = parents.get(node)
        covered = False
        while ancestor is not None:
            if (
                isinstance(ancestor, ast.Call)
                and ast.unparse(ancestor.func) == "pytest.param"
            ):
                covered = "pytest.mark.gpu" in ast.unparse(ancestor)
                break
            if isinstance(ancestor, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decorator_text = [
                    ast.unparse(decorator)
                    for decorator in ancestor.decorator_list
                ]
                covered = any(
                    decorator == "pytest.mark.gpu"
                    for decorator in decorator_text
                )
                break
            ancestor = parents.get(ancestor)
        if not covered:
            missing.append(f"CUDA skip guard at line {node.lineno}")

    assert missing == []


def _generator(seed: int, *, device: torch.device) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def _official_softmax_feature_map(
    data: torch.Tensor,
    is_query: bool,
    projection_matrix: torch.Tensor,
    numerical_stabilizer: float,
) -> torch.Tensor:
    feature_dim = int(data.shape[-1])
    feature_rank = int(projection_matrix.shape[0])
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
    normalized_data = data * data_normalizer
    projected = torch.einsum(
        "bnhd,md->bnhm",
        normalized_data,
        projection_matrix,
    )
    diagonal = normalized_data.square().sum(dim=-1, keepdim=True) / 2.0
    maximum = projected.max(dim=-1, keepdim=True).values
    if not is_query:
        maximum = maximum.max(dim=1, keepdim=True).values
    stabilized = projected - diagonal - maximum
    return rank_normalizer * (
        torch.exp(stabilized) + numerical_stabilizer
    )


def _pinned_dagformer_module():
    _load_dagformer_class()
    return _ISOLATED_DAGFORMER_MODULES["dag_nodeformer"]


def _pinned_full_pool_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    projection_matrix: torch.Tensor,
    tau: float,
    numerical_stabilizer: float,
) -> torch.Tensor:
    module = _pinned_dagformer_module()
    scaled_query = query.unsqueeze(0) / math.sqrt(float(tau))
    scaled_key = key.unsqueeze(0) / math.sqrt(float(tau))
    query_features = module.softmax_kernel_transformation(
        scaled_query,
        True,
        projection_matrix,
        numerical_stabilizer,
    ).permute(1, 0, 2, 3)
    key_features = module.softmax_kernel_transformation(
        scaled_key,
        False,
        projection_matrix,
        numerical_stabilizer,
    ).permute(1, 0, 2, 3)
    values = value.unsqueeze(0).permute(1, 0, 2, 3)
    numerator = module.numerator(query_features, key_features, values).permute(
        1,
        0,
        2,
        3,
    )
    denominator = module.denominator(query_features, key_features).permute(
        1,
        0,
        2,
    ).unsqueeze(-1)
    return (numerator / denominator).squeeze(0)


def _packed_full_pool_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    participating_mask: torch.Tensor,
    projection_matrix: torch.Tensor,
    tau: float,
    numerical_stabilizer: float,
) -> torch.Tensor:
    num_nodes = int(query.shape[0])
    participating = torch.nonzero(participating_mask, as_tuple=False).flatten()
    packed_query = torch.cat((torch.zeros_like(query), query), dim=0)
    packed_key = torch.cat((key, torch.zeros_like(key)), dim=0)
    packed_value = torch.cat((value, torch.zeros_like(value)), dim=0)
    source_index = participating.repeat(int(participating.numel()))
    destination_index = (num_nodes + participating).repeat_interleave(
        int(participating.numel())
    )
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_OBSERVED,
        torch.stack((source_index, destination_index), dim=0),
        graph_ptr=torch.tensor(
            [0, 2 * num_nodes],
            device=query.device,
            dtype=torch.long,
        ),
    )
    output = factorized_graph_attention(
        packed_query,
        packed_key,
        packed_value,
        plan=plan,
        projection_matrix=projection_matrix,
        query_feature_map=_pinned_dagformer_module().softmax_kernel_transformation,
        tau=tau,
        numerical_stabilizer=numerical_stabilizer,
    )
    return output.index_select(0, num_nodes + participating)


def test_dagformer_attention_backend_defaults_and_validation() -> None:
    assert DAGformerConfig().attention_backend == "quadratic"
    assert DAGformerConfig(**_candidate_a_config_kwargs()).attention_backend == "factorized"
    with pytest.raises(ValueError, match="must be explicit"):
        DAGformerConfig(
            **{
                **_candidate_a_config_kwargs(),
                "tau": None,
            }
        )
    with pytest.raises(ValueError, match="auxiliary edge loss"):
        DAGformerConfig(
            **{
                **_candidate_a_config_kwargs(),
                "use_edge_loss": True,
            }
        )
    with pytest.raises(ValueError, match="finite and non-negative"):
        DAGformerConfig(factorized_numerical_stabilizer=float("nan"))
    with pytest.raises(ValueError, match="finite and non-negative"):
        DAGformerConfig(factorized_numerical_stabilizer=float("inf"))
    with pytest.raises(ValueError, match="finite positive"):
        DAGformerConfig(tau=float("nan"))


def test_missing_tau_is_rejected_before_factorized_runtime() -> None:
    with pytest.raises(ValueError, match="must be explicit"):
        normalize_dagformer_tau(None)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(True, id="boolean"),
        pytest.param("0.25", id="numeric-string"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="infinity"),
        pytest.param(0.0, id="zero"),
        pytest.param(-1.0, id="negative"),
    ],
)
def test_runtime_tau_rejects_noncanonical_or_nonpositive_values(value: object) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        normalize_dagformer_tau(value)


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        pytest.param("nb_random_features", 30.5, id="fractional-rank"),
        pytest.param("factorized_projection_seed", 0.5, id="fractional-seed"),
        pytest.param("rb_order", 0.5, id="fractional-rb-order"),
        pytest.param("sat", 0.5, id="fractional-sat"),
        pytest.param(
            "max_context_edges_per_batch",
            True,
            id="boolean-context-edge-budget",
        ),
        pytest.param(
            "complete_dag_eval_contexts_per_batch",
            2.5,
            id="fractional-complete-dag-eval-cap",
        ),
        pytest.param("use_gumbel", 0, id="integer-use-gumbel"),
        pytest.param("use_edge_loss", 0, id="integer-use-edge-loss"),
        pytest.param("use_bn", 1, id="integer-use-bn"),
    ],
)
def test_dagformer_config_rejects_lossy_scalar_coercions(
    field_name: str,
    invalid_value: object,
) -> None:
    with pytest.raises(ValueError, match="exact scalar types"):
        DAGformerConfig(
            **{
                **_candidate_a_config_kwargs(),
                field_name: invalid_value,
            }
        )


@pytest.mark.parametrize(
    "field_name",
    ["max_context_edges_per_batch", "complete_dag_eval_contexts_per_batch"],
)
def test_dagformer_context_limits_reject_negative_values(field_name: str) -> None:
    with pytest.raises(ValueError, match="must be non-negative"):
        DAGformerConfig(
            **{
                **_candidate_a_config_kwargs(),
                field_name: -1,
            }
        )


@pytest.mark.parametrize("sat", [-1, 1])
def test_factorized_dagformer_rejects_every_nonzero_sat(sat: int) -> None:
    with pytest.raises(ValueError, match="requires sat=0"):
        DAGformerConfig(
            **{
                **_candidate_a_config_kwargs(),
                "sat": sat,
            }
        )


def test_observed_pool_ties_select_canonical_source_and_feature_gradient() -> None:
    projected_keys = torch.tensor(
        [
            [[5.0, 5.0, 0.0]],
            [[5.0, 1.0, 5.0]],
            [[4.0, 3.0, 2.0]],
            [[0.0, 0.0, 0.0]],
        ],
        requires_grad=True,
    )
    # Put source 1 before source 0 to prove tie selection is based on the
    # canonical source index rather than the incidental edge order.
    pool_maxima = _first_source_pool_maximum(
        projected_keys,
        source_index=torch.tensor([1, 0, 2], dtype=torch.long),
        destination_index=torch.tensor([3, 3, 3], dtype=torch.long),
        num_nodes=4,
    )

    assert pool_maxima[3, 0].item() == 5.0
    pool_maxima[3, 0].backward()
    expected_gradient = torch.zeros_like(projected_keys)
    expected_gradient[0, 0, 0] = 1.0
    assert torch.equal(projected_keys.grad, expected_gradient)


def test_complete_prefix_tie_selects_smallest_source_even_when_seen_later() -> None:
    earlier_value = torch.tensor([[[5.0]]], requires_grad=True)
    later_lower_source_value = torch.tensor([[[5.0]]], requires_grad=True)
    updated, source = _canonical_running_pool_maximum(
        later_lower_source_value,
        torch.tensor([[[0]]]),
        earlier_value,
        torch.tensor([[[2]]]),
    )

    assert torch.equal(source, torch.tensor([[[0]]]))
    updated.sum().backward()
    assert torch.equal(earlier_value.grad, torch.zeros_like(earlier_value))
    assert torch.equal(
        later_lower_source_value.grad,
        torch.ones_like(later_lower_source_value),
    )


def test_complete_prefix_ties_select_lowest_source_and_feature_gradient() -> None:
    earlier_higher_source = torch.tensor(
        [[[5.0, 5.0, 0.0]]],
        requires_grad=True,
    )
    later_lower_source = torch.tensor(
        [[[5.0, 1.0, 5.0]]],
        requires_grad=True,
    )
    running_maximum = _canonical_complete_key_feature_maximum(
        earlier_higher_source
    )
    current_maximum = _canonical_complete_key_feature_maximum(
        later_lower_source
    )
    updated, source = _canonical_running_pool_maximum(
        current_maximum,
        torch.tensor([[[0]]]),
        running_maximum,
        torch.tensor([[[2]]]),
    )

    assert torch.equal(source, torch.tensor([[[0]]]))
    updated.sum().backward()
    assert torch.equal(
        earlier_higher_source.grad,
        torch.zeros_like(earlier_higher_source),
    )
    expected_later_gradient = torch.zeros_like(later_lower_source)
    expected_later_gradient[0, 0, 0] = 1.0
    assert torch.equal(later_lower_source.grad, expected_later_gradient)


def _projection_model_with_seed_recording(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[int],
) -> torch.nn.Module:

    def create_projection_matrix(
        num_rows: int,
        num_columns: int,
        *,
        seed: int,
    ) -> torch.Tensor:
        calls.append(int(seed))
        torch.manual_seed(seed)
        return torch.randn(num_rows, num_columns)

    class ProjectionConv(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nb_random_features = 5
            self.out_channels = 3
            self.use_edge_loss = False

        def forward(self, values: torch.Tensor) -> torch.Tensor:
            return values

    class ProjectionModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.convs = torch.nn.ModuleList(ProjectionConv() for _ in range(3))

    monkeypatch.setitem(
        ProjectionConv.forward.__globals__,
        "create_projection_matrix",
        create_projection_matrix,
    )
    return ProjectionModel()


def test_factorized_projection_generation_preserves_rng_and_uses_layer_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    model = _projection_model_with_seed_recording(monkeypatch, calls)
    base_seed = 37
    torch.manual_seed(1_234)
    cpu_state_before = torch.random.get_rng_state().clone()

    _patch_dagformer_factorized_convs(
        model,
        projection_seed=base_seed,
        numerical_stabilizer=1e-6,
    )

    assert torch.equal(torch.random.get_rng_state(), cpu_state_before)
    assert calls == [base_seed + layer_index for layer_index in range(3)]
    for layer_index, conv in enumerate(model.convs):
        expected = torch.randn(
            5,
            3,
            generator=torch.Generator().manual_seed(base_seed + layer_index),
        )
        assert torch.equal(conv._mi_factorized_projection, expected)
        assert f"convs.{layer_index}._mi_factorized_projection" in model.state_dict()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_factorized_projection_generation_preserves_cuda_rng_and_layer_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    model = _projection_model_with_seed_recording(monkeypatch, calls)
    base_seed = 37
    torch.cuda.manual_seed_all(9_876)
    cuda_states_before = [
        state.clone() for state in torch.cuda.get_rng_state_all()
    ]

    _patch_dagformer_factorized_convs(
        model,
        projection_seed=base_seed,
        numerical_stabilizer=1e-6,
    )

    assert all(
        torch.equal(actual, expected)
        for actual, expected in zip(
            torch.cuda.get_rng_state_all(),
            cuda_states_before,
            strict=True,
        )
    )
    assert calls == [base_seed + layer_index for layer_index in range(3)]


def test_factorized_operator_contract_records_pool_specific_stabilization() -> None:
    factorized = dagformer_operator_contract(
        attention_backend="factorized",
        random_feature_rank=5,
        projection_seed=7,
        numerical_stabilizer=1e-6,
        dagformer_tau=0.25,
    )
    quadratic = dagformer_operator_contract(
        attention_backend="quadratic",
        random_feature_rank=5,
        projection_seed=7,
        numerical_stabilizer=1e-6,
        dagformer_tau=None,
    )

    assert factorized["version"] == DAGFORMER_FACTORIZED_OPERATOR_CONTRACT_VERSION
    assert factorized["key_stabilization_policy"] == "pinned_per_pool_feature_max"
    assert factorized["key_stabilization_gradient_policy"] == "upstream_attached"
    assert factorized["complete_dag_prefix_policy"] == (
        "exclusive_running_max_with_rescaled_exponential_statistics"
    )
    assert factorized["complete_dag_empty_prefix_policy"] == (
        "strict_zero_with_unread_branch_isolation"
    )
    assert factorized["tied_maximum_source_policy"] == (
        "minimum_flattened_source_index_per_pool_and_head"
    )
    assert factorized["singleton_pool_policy"] == (
        "exact_value_identity_with_positive_epsilon"
    )
    assert factorized["dagformer_tau"] == 0.25
    assert factorized["temperature_fidelity_status"] == (
        "explicit_noncanonical_temperature"
    )
    assert factorized["launch_ready"] is False
    assert "log_feature_clamp" not in factorized
    assert quadratic == {
        "version": DAGFORMER_QUADRATIC_OPERATOR_CONTRACT_VERSION,
        "attention_backend": "quadratic",
        "upstream_commit": "a8be0672eb09f5cfc31677d644b584474011ff7e",
        "mask_plan_version": 1,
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


def test_factorized_temperature_changes_attention() -> None:
    query = torch.tensor([[[0.5, -0.25]], [[1.0, 0.75]], [[-0.5, 0.25]]])
    key = torch.tensor([[[0.25, 0.5]], [[-0.75, 0.5]], [[1.0, -0.5]]])
    value = torch.tensor([[[1.0, 0.0]], [[0.0, 2.0]], [[-1.0, 1.0]]])
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_OBSERVED,
        torch.tensor([[0, 1, 0, 2], [2, 2, 1, 1]], dtype=torch.long),
    )
    kwargs = {
        "plan": plan,
        "projection_matrix": torch.eye(2),
        "query_feature_map": _official_softmax_feature_map,
        "numerical_stabilizer": 1e-6,
    }

    tau_quarter = factorized_graph_attention(
        query,
        key,
        value,
        tau=0.25,
        **kwargs,
    )
    tau_one = factorized_graph_attention(
        query,
        key,
        value,
        tau=1.0,
        **kwargs,
    )

    assert not torch.allclose(tau_quarter, tau_one)


def test_pool_key_transformation_matches_pinned_official_full_pool() -> None:
    generator = torch.Generator().manual_seed(4)
    data = torch.randn(2, 5, 3, 4, generator=generator, requires_grad=True)
    projection = torch.randn(7, 4, generator=generator)
    official = _pinned_dagformer_module().softmax_kernel_transformation(
        data,
        False,
        projection,
        1e-6,
    )
    local = pool_softmax_key_transformation(data, projection, 1e-6)

    torch.testing.assert_close(local, official, rtol=2e-6, atol=2e-7)


def _allowed_sources(
    plan: FactorizedAttentionPlan,
    *,
    num_nodes: int,
) -> list[list[int]]:
    allowed = [[] for _ in range(num_nodes)]
    if plan.graph_connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        for src, dst in zip(
            plan.edge_index[0].tolist(),
            plan.edge_index[1].tolist(),
            strict=True,
        ):
            allowed[int(dst)].append(int(src))
    elif plan.graph_connectivity == GRAPH_CONNECTIVITY_COMPLETE_DAG:
        assert plan.topological_order is not None
        assert plan.graph_ptr is not None
        for start, end in zip(
            plan.graph_ptr[:-1].tolist(),
            plan.graph_ptr[1:].tolist(),
            strict=True,
        ):
            segment = plan.topological_order[int(start) : int(end)].tolist()
            for position, dst in enumerate(segment):
                allowed[int(dst)].extend(int(src) for src in segment[:position])
    return allowed


def _brute_force_factorized_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    plan: FactorizedAttentionPlan,
    projection_matrix: torch.Tensor,
    tau: float,
    numerical_stabilizer: float,
) -> torch.Tensor:
    query_features = _official_softmax_feature_map(
        (query / tau**0.5).unsqueeze(0),
        True,
        projection_matrix,
        numerical_stabilizer,
    ).squeeze(0)
    outputs = (query + key + value) * 0.0
    for dst, sources in enumerate(_allowed_sources(plan, num_nodes=int(value.shape[0]))):
        if not sources:
            continue
        source_index = torch.tensor(sources, dtype=torch.long, device=value.device)
        source_keys = _official_softmax_feature_map(
            (key.index_select(0, source_index) / tau**0.5).unsqueeze(0),
            False,
            projection_matrix,
            numerical_stabilizer,
        ).squeeze(0)
        weights = torch.einsum("hm,shm->sh", query_features[dst], source_keys)
        numerator = torch.einsum(
            "sh,shd->hd",
            weights,
            value.index_select(0, source_index),
        )
        outputs[dst] = numerator / weights.sum(dim=0).unsqueeze(-1)
    return outputs


def test_full_pool_empty_mask_matches_official_dagformer_output(
    factorized_fidelity_device: torch.device,
) -> None:
    device = factorized_fidelity_device
    generator = _generator(21, device=device)
    query = torch.randn(5, 2, 3, generator=generator, device=device)
    key = torch.randn(5, 2, 3, generator=generator, device=device) * torch.tensor(
        [0.5, 1.0, 1.5, 2.0, 3.0],
        device=device,
    ).view(5, 1, 1)
    value = torch.randn(5, 2, 3, generator=generator, device=device)
    projection = torch.randn(7, 3, generator=generator, device=device)
    participating_mask = torch.ones(5, device=device, dtype=torch.bool)
    optimized = _packed_full_pool_attention(
        query,
        key,
        value,
        participating_mask=participating_mask,
        projection_matrix=projection,
        tau=0.4,
        numerical_stabilizer=1e-6,
    )
    module = _pinned_dagformer_module()
    official = module.kernelized_softmax(
        query.unsqueeze(0),
        key.unsqueeze(0),
        value.unsqueeze(0),
        module.softmax_kernel_transformation,
        projection_matrix=projection,
        tau=0.4,
        return_weight=False,
    ).squeeze(0)

    assert optimized.device == device
    assert official.device == device
    torch.testing.assert_close(optimized, official, rtol=2e-5, atol=2e-6)


def test_masked_pool_matches_official_unmasked_subgraph(
    factorized_fidelity_device: torch.device,
) -> None:
    device = factorized_fidelity_device
    generator = _generator(22, device=device)
    query = torch.randn(6, 2, 3, generator=generator, device=device)
    key = torch.randn(6, 2, 3, generator=generator, device=device)
    value = torch.randn(6, 2, 3, generator=generator, device=device)
    projection = torch.randn(5, 3, generator=generator, device=device)
    participating_mask = torch.tensor(
        [True, False, True, True, False, True],
        device=device,
        dtype=torch.bool,
    )
    participating = torch.nonzero(participating_mask, as_tuple=False).flatten()
    optimized = _packed_full_pool_attention(
        query,
        key,
        value,
        participating_mask=participating_mask,
        projection_matrix=projection,
        tau=0.25,
        numerical_stabilizer=1e-6,
    )
    official = _pinned_full_pool_attention(
        query.index_select(0, participating),
        key.index_select(0, participating),
        value.index_select(0, participating),
        projection_matrix=projection,
        tau=0.25,
        numerical_stabilizer=1e-6,
    )

    assert optimized.device == device
    assert official.device == device
    torch.testing.assert_close(optimized, official, rtol=2e-5, atol=2e-6)


def test_keys_outside_pool_are_bit_identical_and_zero_influence(
    factorized_fidelity_device: torch.device,
) -> None:
    device = factorized_fidelity_device
    generator = _generator(23, device=device)
    query = torch.randn(6, 2, 3, generator=generator, device=device)
    key = torch.randn(
        6,
        2,
        3,
        generator=generator,
        device=device,
        requires_grad=True,
    )
    value = torch.randn(6, 2, 3, generator=generator, device=device)
    projection = torch.randn(5, 3, generator=generator, device=device)
    participating_mask = torch.tensor(
        [True, False, True, True, False, True],
        device=device,
        dtype=torch.bool,
    )
    packed_kwargs = {
        "participating_mask": participating_mask,
        "projection_matrix": projection,
        "tau": 0.25,
        "numerical_stabilizer": 1e-6,
    }
    baseline = _packed_full_pool_attention(query, key, value, **packed_kwargs)
    masked_replacement = torch.tensor(
        [[10_000.0, -8_000.0, 6_000.0], [9_000.0, -7_000.0, 5_000.0]],
        device=device,
    )
    for masked_node in torch.nonzero(
        ~participating_mask,
        as_tuple=False,
    ).flatten():
        perturbed_key = key.detach().clone()
        perturbed_key[int(masked_node.item())] = masked_replacement
        perturbed = _packed_full_pool_attention(
            query,
            perturbed_key,
            value,
            **packed_kwargs,
        )
        assert torch.equal(perturbed, baseline)
    key_gradient = torch.autograd.grad(baseline.sum(), key)[0]
    assert torch.equal(
        key_gradient[~participating_mask],
        torch.zeros_like(key_gradient[~participating_mask]),
    )

    order = torch.tensor([2, 0, 3, 1, 4], device=device, dtype=torch.long)
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
        torch.empty((2, 0), device=device, dtype=torch.long),
        topological_order=order,
        graph_ptr=torch.tensor([0, 5], device=device, dtype=torch.long),
    )
    causal_generator = _generator(44, device=device)
    causal_query = torch.randn(
        5,
        2,
        3,
        generator=causal_generator,
        device=device,
    )
    causal_key = torch.randn(
        5,
        2,
        3,
        generator=causal_generator,
        device=device,
        requires_grad=True,
    )
    causal_value = torch.randn(
        5,
        2,
        3,
        generator=causal_generator,
        device=device,
    )
    causal_projection = torch.randn(
        5,
        3,
        generator=causal_generator,
        device=device,
    )
    causal_kwargs = {
        "plan": plan,
        "projection_matrix": causal_projection,
        "query_feature_map": (
            _pinned_dagformer_module().softmax_kernel_transformation
        ),
        "tau": 0.25,
        "numerical_stabilizer": 1e-6,
    }
    causal_baseline = factorized_graph_attention(
        causal_query,
        causal_key,
        causal_value,
        **causal_kwargs,
    )
    target = int(order[2].item())
    nonancestors = order[2:]
    causal_replacement = torch.tensor(
        [[7_000.0, -5_000.0, 3_000.0], [6_000.0, -4_000.0, 2_000.0]],
        device=device,
    )
    for nonancestor in nonancestors:
        perturbed_key = causal_key.detach().clone()
        perturbed_key[int(nonancestor.item())] = causal_replacement
        perturbed = factorized_graph_attention(
            causal_query,
            perturbed_key,
            causal_value,
            **causal_kwargs,
        )
        assert torch.equal(perturbed[target], causal_baseline[target])
    causal_gradient = torch.autograd.grad(
        causal_baseline[target].sum(),
        causal_key,
    )[0]
    assert torch.equal(
        causal_gradient.index_select(0, nonancestors),
        torch.zeros_like(causal_gradient.index_select(0, nonancestors)),
    )


@pytest.mark.parametrize("numerical_stabilizer", [1e-6, 1e-2])
def test_full_pool_gradients_match_official_dagformer(
    numerical_stabilizer: float,
    factorized_fidelity_device: torch.device,
) -> None:
    device = factorized_fidelity_device
    generator = _generator(24, device=device)
    query = torch.randn(
        4,
        2,
        3,
        generator=generator,
        device=device,
        requires_grad=True,
    )
    key = torch.randn(
        4,
        2,
        3,
        generator=generator,
        device=device,
        requires_grad=True,
    )
    value = torch.randn(
        4,
        2,
        3,
        generator=generator,
        device=device,
        requires_grad=True,
    )
    projection = torch.randn(6, 3, generator=generator, device=device)
    participating_mask = torch.ones(4, device=device, dtype=torch.bool)
    optimized = _packed_full_pool_attention(
        query,
        key,
        value,
        participating_mask=participating_mask,
        projection_matrix=projection,
        tau=0.5,
        numerical_stabilizer=numerical_stabilizer,
    )
    official = _pinned_full_pool_attention(
        query,
        key,
        value,
        projection_matrix=projection,
        tau=0.5,
        numerical_stabilizer=numerical_stabilizer,
    )
    cotangent = torch.randn(
        optimized.shape,
        generator=generator,
        device=device,
    )
    optimized_gradients = torch.autograd.grad(
        (optimized * cotangent).sum(),
        (query, key, value),
        retain_graph=True,
    )
    official_gradients = torch.autograd.grad(
        (official * cotangent).sum(),
        (query, key, value),
    )

    torch.testing.assert_close(optimized, official, rtol=2e-5, atol=2e-6)
    for optimized_gradient, official_gradient in zip(
        optimized_gradients,
        official_gradients,
        strict=True,
    ):
        assert optimized_gradient.device == device
        assert official_gradient.device == device
        torch.testing.assert_close(
            optimized_gradient,
            official_gradient,
            rtol=5e-5,
            atol=5e-6,
        )


@pytest.mark.parametrize(
    "plan",
    [
        FactorizedAttentionPlan(
            GRAPH_CONNECTIVITY_OBSERVED,
            torch.tensor([[0, 2, 1, 3], [1, 1, 3, 4]], dtype=torch.long),
        ),
        FactorizedAttentionPlan(
            GRAPH_CONNECTIVITY_NO_EDGES,
            torch.empty((2, 0), dtype=torch.long),
        ),
        FactorizedAttentionPlan(
            GRAPH_CONNECTIVITY_COMPLETE_DAG,
            torch.empty((2, 0), dtype=torch.long),
            topological_order=torch.tensor([2, 0, 1, 5, 3, 4], dtype=torch.long),
            graph_ptr=torch.tensor([0, 3, 6], dtype=torch.long),
        ),
    ],
)
def test_factorized_reductions_match_brute_force_forward_and_gradients(
    plan: FactorizedAttentionPlan,
) -> None:
    generator = torch.Generator().manual_seed(9)
    query = torch.randn(6, 2, 3, generator=generator, requires_grad=True)
    key = torch.randn(6, 2, 3, generator=generator, requires_grad=True)
    value = torch.randn(6, 2, 3, generator=generator, requires_grad=True)
    projection = torch.randn(5, 3, generator=generator)
    optimized = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=projection,
        query_feature_map=_official_softmax_feature_map,
        tau=0.5,
        numerical_stabilizer=1e-6,
    )
    reference = _brute_force_factorized_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=projection,
        tau=0.5,
        numerical_stabilizer=1e-6,
    )
    torch.testing.assert_close(optimized, reference, rtol=1e-5, atol=1e-6)
    optimized_gradients = torch.autograd.grad(
        optimized.square().sum(),
        (query, key, value),
        retain_graph=True,
    )
    reference_gradients = torch.autograd.grad(
        reference.square().sum(),
        (query, key, value),
    )
    for optimized_gradient, reference_gradient in zip(
        optimized_gradients,
        reference_gradients,
        strict=True,
    ):
        torch.testing.assert_close(
            optimized_gradient,
            reference_gradient,
            rtol=2e-5,
            atol=2e-6,
        )


def test_complete_dag_profile_events_report_live_storage_and_stack_stage(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MI_PROFILE_EVENTS", "1")
    monkeypatch.setenv("MI_PROFILE_STDOUT", "1")
    generator = torch.Generator().manual_seed(91)
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
        torch.empty((2, 0), dtype=torch.long),
        topological_order=torch.arange(6, dtype=torch.long),
        graph_ptr=torch.tensor([0, 3, 6], dtype=torch.long),
    )

    output = factorized_graph_attention(
        torch.randn(6, 2, 3, generator=generator),
        torch.randn(6, 2, 3, generator=generator),
        torch.randn(6, 2, 3, generator=generator),
        plan=plan,
        projection_matrix=torch.randn(5, 3, generator=generator),
        query_feature_map=_official_softmax_feature_map,
        tau=0.5,
        numerical_stabilizer=1e-6,
    )

    assert output.shape == (6, 2, 3)
    events = [
        json.loads(line[len("[profile] ") :])
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[profile] ")
    ]
    rank_state = next(
        event
        for event in events
        if event["tag"] == "factorized attention rank state"
    )
    ordered_state = next(
        event
        for event in events
        if event["tag"] == "factorized complete dag ordered tensors"
    )
    pre_stack = next(
        event
        for event in events
        if event["tag"] == "factorized complete dag prefix pre-stack"
    )
    stack_events = [
        event
        for event in events
        if event["tag"] == "factorized complete dag prefix stack"
    ]
    released_state = next(
        event
        for event in events
        if event["tag"] == "factorized complete dag ordered inputs released"
    )

    assert rank_state["fields"]["feature_rank"] == 5
    assert ordered_state["fields"] == {
        "feature_rank": 5,
        "num_graphs": 2,
        "num_heads": 2,
        "nodes_per_graph": 3,
        "value_dim": 3,
    }
    assert pre_stack["fields"]["stack_shape"] == [2, 2, 2, 3]
    assert pre_stack["fields"]["stack_numel"] == 24
    assert pre_stack["fields"]["stack_bytes"] == 96
    assert {event["phase"] for event in stack_events} == {"start", "end"}
    assert released_state["fields"] == {
        "num_graphs": 2,
        "num_heads": 2,
        "nodes_per_graph": 3,
        "value_dim": 3,
    }
    for event in (rank_state, ordered_state, pre_stack):
        assert event["tensors"]
        assert all(
            tensor["storage_data_ptr"] is not None
            and tensor["storage_nbytes"] >= tensor["numel"] * tensor["element_size"]
            for tensor in event["tensors"]
        )


def test_complete_dag_releases_ordered_inputs_before_output_reordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ordered_input_references: list[weakref.ReferenceType[torch.Tensor]] = []
    released_observations: list[bool] = []

    def capture_ordered_inputs(
        ordered_queries: torch.Tensor,
        ordered_projected_keys: torch.Tensor,
        ordered_key_diagonal: torch.Tensor,
        ordered_values: torch.Tensor,
        *,
        ordered_raw_queries: torch.Tensor,
        ordered_raw_keys: torch.Tensor,
        **_kwargs,
    ) -> torch.Tensor:
        ordered_input_references.extend(
            weakref.ref(tensor)
            for tensor in (
                ordered_queries,
                ordered_projected_keys,
                ordered_key_diagonal,
                ordered_values,
                ordered_raw_queries,
                ordered_raw_keys,
            )
        )
        return ordered_values.clone()

    def observe_release(tag: str, *_tensors: torch.Tensor, **_fields) -> None:
        if tag == "factorized complete dag ordered inputs released":
            released_observations.append(
                all(reference() is None for reference in ordered_input_references)
            )

    monkeypatch.setattr(
        "mi.importance.learned.backends.factorized_attention."
        "_streamed_exclusive_prefix_attention",
        capture_ordered_inputs,
    )
    monkeypatch.setattr(
        "mi.importance.learned.backends.factorized_attention.profile_mark",
        observe_release,
    )
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
        torch.empty((2, 0), dtype=torch.long),
        topological_order=torch.arange(6, dtype=torch.long),
        graph_ptr=torch.tensor([0, 3, 6], dtype=torch.long),
    )

    output = factorized_graph_attention(
        torch.randn(6, 2, 3),
        torch.randn(6, 2, 3),
        torch.randn(6, 2, 3),
        plan=plan,
        projection_matrix=torch.randn(5, 3),
        query_feature_map=_official_softmax_feature_map,
        tau=0.5,
        numerical_stabilizer=1e-6,
    )

    assert output.shape == (6, 2, 3)
    assert len(ordered_input_references) == 6
    assert released_observations == [True]


def test_complete_singleton_prefix_is_exact_value_identity(
    factorized_fidelity_device: torch.device,
) -> None:
    """A one-key prefix has an exact output and zero query and key derivatives.

    The numerator is ``N = D * v`` over a denominator ``D >= epsilon**2``, so the output
    is the sole predecessor value and both derivatives vanish analytically.
    Computing them instead lands on a cancellation the float32 path cannot resolve:
    ``beta = 3.5763e-7`` from building the key and key-value terms separately,
    ``xi = 1.431e-6`` from the rank-five products under the order-agnostic ``gamma_9``
    bound, and ``delta = 1.788e-6`` once feature construction and division are included.
    PyTorch 2.5.1's numerator and denominator backward branches cancel against each other,
    so the residue is absolute rather than relative, at ``gamma_7``, and the query-map
    backward runs a 19-operation longest path.
    With ``kappa_j = 2 ||v||^2 sum_m |J_mj| K_m / D``, the bound is

        ``{2 delta(1 + delta) kappa_j
        + 2 gamma_7 kappa_j [(1 + delta)(1 + beta) + (1 + delta)^2]} (1 + gamma_19)``

    which at the failing seed-nine coordinate, ``kappa_j = 19.06747``, comes to
    ``1.00014e-4`` with TF32 disabled by the fidelity fixture.
    Returning the identity keeps CPU and CUDA in parity without widening the tolerance to
    cover that.
    """
    device = factorized_fidelity_device
    generator = _generator(25, device=device)
    order = torch.tensor([1, 0], device=device, dtype=torch.long)
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
        torch.empty((2, 0), device=device, dtype=torch.long),
        topological_order=order,
        graph_ptr=torch.tensor([0, 2], device=device, dtype=torch.long),
    )
    query = torch.randn(
        2,
        2,
        3,
        generator=generator,
        device=device,
        requires_grad=True,
    )
    key = torch.randn(
        2,
        2,
        3,
        generator=generator,
        device=device,
        requires_grad=True,
    )
    value = torch.randn(
        2,
        2,
        3,
        generator=generator,
        device=device,
        requires_grad=True,
    )
    output = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=torch.randn(5, 3, generator=generator, device=device),
        query_feature_map=_official_softmax_feature_map,
        tau=0.5,
        numerical_stabilizer=1e-6,
    )
    source = int(order[0].item())
    target = int(order[1].item())
    assert torch.equal(output[target], value[source])

    cotangent = torch.randn(value[source].shape, generator=generator, device=device)
    query_gradient, key_gradient, value_gradient = torch.autograd.grad(
        (output[target] * cotangent).sum(),
        (query, key, value),
    )
    assert torch.equal(query_gradient, torch.zeros_like(query_gradient))
    assert torch.equal(key_gradient, torch.zeros_like(key_gradient))
    expected_value_gradient = torch.zeros_like(value_gradient)
    expected_value_gradient[source] = cotangent
    assert torch.equal(value_gradient, expected_value_gradient)


def test_no_edge_plan_has_zero_cross_node_output_and_influence() -> None:
    query = torch.randn(4, 2, 3, requires_grad=True)
    key = torch.randn(4, 2, 3, requires_grad=True)
    value = torch.randn(4, 2, 3, requires_grad=True)
    projection = torch.eye(3)
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_NO_EDGES,
        torch.empty((2, 0), dtype=torch.long),
    )
    output = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=projection,
        query_feature_map=_official_softmax_feature_map,
        tau=1.0,
        numerical_stabilizer=1e-6,
    )
    assert torch.equal(output, torch.zeros_like(output))
    gradients = torch.autograd.grad(output.sum(), (query, key, value), retain_graph=True)
    for gradient in gradients:
        assert torch.equal(gradient, torch.zeros_like(gradient))
    perturbed_value = value.detach().clone()
    perturbed_value[0] += 100.0
    perturbed = factorized_graph_attention(
        query,
        key,
        perturbed_value,
        plan=plan,
        projection_matrix=projection,
        query_feature_map=_official_softmax_feature_map,
        tau=1.0,
        numerical_stabilizer=1e-6,
    )
    assert torch.equal(perturbed, output)


@pytest.mark.parametrize(
    "graph_connectivity",
    [GRAPH_CONNECTIVITY_NO_EDGES, GRAPH_CONNECTIVITY_OBSERVED],
)
def test_empty_attention_pool_is_strict_zero_for_nonfinite_inputs(
    graph_connectivity: str,
    factorized_fidelity_device: torch.device,
) -> None:
    device = factorized_fidelity_device
    query = torch.full(
        (3, 2, 2),
        float("nan"),
        device=device,
        requires_grad=True,
    )
    key = torch.full(
        (3, 2, 2),
        float("inf"),
        device=device,
        requires_grad=True,
    )
    value = torch.full(
        (3, 2, 2),
        float("-inf"),
        device=device,
        requires_grad=True,
    )
    plan = FactorizedAttentionPlan(
        graph_connectivity,
        torch.empty((2, 0), dtype=torch.long, device=device),
    )

    output = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=torch.eye(2, device=device),
        query_feature_map=_official_softmax_feature_map,
        tau=0.5,
        numerical_stabilizer=1e-6,
    )

    assert torch.equal(output, torch.zeros_like(output))
    gradients = torch.autograd.grad(output.sum(), (query, key, value))
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
        assert torch.equal(gradient, torch.zeros_like(gradient))


@pytest.mark.parametrize(
    "graph_connectivity",
    [
        GRAPH_CONNECTIVITY_OBSERVED,
        GRAPH_CONNECTIVITY_NO_EDGES,
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
    ],
)
def test_factorized_cpu_autocast_matches_explicit_float32_output_and_gradients(
    graph_connectivity: str,
) -> None:
    generator = torch.Generator().manual_seed(42)
    base_inputs = tuple(
        torch.randn(4, 2, 3, generator=generator)
        for _ in range(3)
    )
    if graph_connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        plan = FactorizedAttentionPlan(
            graph_connectivity,
            torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        )
    elif graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        plan = FactorizedAttentionPlan(
            graph_connectivity,
            torch.empty((2, 0), dtype=torch.long),
        )
    else:
        plan = FactorizedAttentionPlan(
            graph_connectivity,
            torch.empty((2, 0), dtype=torch.long),
            topological_order=torch.arange(4, dtype=torch.long),
            graph_ptr=torch.tensor([0, 4], dtype=torch.long),
        )

    def _run(*, autocast_enabled: bool):
        inputs = tuple(value.clone().requires_grad_() for value in base_inputs)
        with torch.autocast(
            device_type="cpu",
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            output = factorized_graph_attention(
                *inputs,
                plan=plan,
                projection_matrix=torch.eye(3),
                query_feature_map=_official_softmax_feature_map,
                tau=_FACTORIZED_TEMPERATURE_TEST_VALUE,
                numerical_stabilizer=1e-6,
            )
        gradients = torch.autograd.grad(output.square().sum(), inputs)
        return output, gradients

    reference_output, reference_gradients = _run(autocast_enabled=False)
    autocast_output, autocast_gradients = _run(autocast_enabled=True)

    torch.testing.assert_close(
        autocast_output,
        reference_output,
        rtol=0.0,
        atol=0.0,
    )
    for autocast_gradient, reference_gradient in zip(
        autocast_gradients,
        reference_gradients,
        strict=True,
    ):
        torch.testing.assert_close(
            autocast_gradient,
            reference_gradient,
            rtol=0.0,
            atol=0.0,
        )


def test_complete_empty_prefix_is_strict_zero_for_nonfinite_inputs(
    factorized_fidelity_device: torch.device,
) -> None:
    device = factorized_fidelity_device
    order = torch.tensor([1, 0], dtype=torch.long, device=device)
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
        torch.empty((2, 0), dtype=torch.long, device=device),
        topological_order=order,
        graph_ptr=torch.tensor([0, 2], dtype=torch.long, device=device),
    )
    query = torch.tensor(
        [[[0.0, 1.0]], [[float("nan"), 2.0]]],
        device=device,
        requires_grad=True,
    )
    key = torch.tensor(
        [[[1.0, 0.0]], [[float("inf"), 3.0]]],
        device=device,
        requires_grad=True,
    )
    value = torch.tensor(
        [[[2.0, 1.0]], [[float("-inf"), 4.0]]],
        device=device,
        requires_grad=True,
    )

    output = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=torch.eye(2, device=device),
        query_feature_map=_official_softmax_feature_map,
        tau=_FACTORIZED_TEMPERATURE_TEST_VALUE,
        numerical_stabilizer=1e-6,
    )
    gradients = torch.autograd.grad(output[order[0]].sum(), (query, key, value))

    assert torch.equal(output[order[0]], torch.zeros_like(output[order[0]]))
    for gradient in gradients:
        assert torch.equal(gradient, torch.zeros_like(gradient))
        assert torch.isfinite(gradient).all()


def test_complete_singleton_ignores_nonfinite_query_and_key_exactly(
    factorized_fidelity_device: torch.device,
) -> None:
    device = factorized_fidelity_device
    order = torch.tensor([0, 1], dtype=torch.long, device=device)
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
        torch.empty((2, 0), dtype=torch.long, device=device),
        topological_order=order,
        graph_ptr=torch.tensor([0, 2], dtype=torch.long, device=device),
    )
    query = torch.tensor(
        [[[0.0, 1.0]], [[float("nan"), 2.0]]],
        device=device,
        requires_grad=True,
    )
    key = torch.tensor(
        [[[float("inf"), 0.0]], [[1.0, 3.0]]],
        device=device,
        requires_grad=True,
    )
    value = torch.tensor(
        [[[2.0, -1.0]], [[4.0, 3.0]]],
        device=device,
        requires_grad=True,
    )

    output = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=torch.eye(2, device=device),
        query_feature_map=_official_softmax_feature_map,
        tau=_FACTORIZED_TEMPERATURE_TEST_VALUE,
        numerical_stabilizer=1e-6,
    )
    gradients = torch.autograd.grad(output[1].sum(), (query, key, value))

    assert torch.equal(output[1], value[0])
    assert torch.equal(gradients[0], torch.zeros_like(query))
    assert torch.equal(gradients[1], torch.zeros_like(key))
    expected_value_gradient = torch.zeros_like(value)
    expected_value_gradient[0] = 1.0
    assert torch.equal(gradients[2], expected_value_gradient)


def test_observed_singleton_is_exact_identity_inside_mixed_pools() -> None:
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_OBSERVED,
        torch.tensor([[0, 2, 4], [1, 3, 3]], dtype=torch.long),
        graph_ptr=torch.tensor([0, 5], dtype=torch.long),
    )
    query = torch.tensor(
        [
            [[0.0, 1.0]],
            [[float("nan"), 2.0]],
            [[0.5, -1.0]],
            [[1.0, 0.25]],
            [[-0.5, 0.75]],
        ],
        requires_grad=True,
    )
    key = torch.tensor(
        [
            [[float("inf"), 0.0]],
            [[1.0, 3.0]],
            [[0.25, -0.5]],
            [[0.5, 1.0]],
            [[-0.75, 0.5]],
        ],
        requires_grad=True,
    )
    value = torch.tensor(
        [
            [[2.0, -1.0]],
            [[4.0, 3.0]],
            [[1.0, 0.5]],
            [[-2.0, 1.0]],
            [[0.25, 2.0]],
        ],
        requires_grad=True,
    )

    output = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=torch.eye(2),
        query_feature_map=_official_softmax_feature_map,
        tau=_FACTORIZED_TEMPERATURE_TEST_VALUE,
        numerical_stabilizer=1e-6,
    )
    cotangent = torch.tensor([[1.5, -0.5]])
    gradients = torch.autograd.grad(
        (output[1] * cotangent).sum(),
        (query, key, value),
    )

    assert torch.equal(output[1], value[0])
    assert torch.equal(gradients[0], torch.zeros_like(query))
    assert torch.equal(gradients[1], torch.zeros_like(key))
    assert torch.isfinite(gradients[0]).all()
    assert torch.isfinite(gradients[1]).all()
    expected_value_gradient = torch.zeros_like(value)
    expected_value_gradient[0] = cotangent
    assert torch.equal(gradients[2], expected_value_gradient)


@pytest.mark.parametrize(
    ("plan", "target_node", "disallowed_node"),
    [
        (
            FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_OBSERVED,
                torch.tensor([[0, 2], [1, 3]], dtype=torch.long),
                graph_ptr=torch.tensor([0, 4], dtype=torch.long),
            ),
            1,
            2,
        ),
        (
            FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_COMPLETE_DAG,
                torch.empty((2, 0), dtype=torch.long),
                topological_order=torch.arange(4, dtype=torch.long),
                graph_ptr=torch.tensor([0, 4], dtype=torch.long),
            ),
            2,
            3,
        ),
    ],
)
def test_masked_nodes_have_zero_output_and_gradient_influence(
    plan: FactorizedAttentionPlan,
    target_node: int,
    disallowed_node: int,
) -> None:
    generator = torch.Generator().manual_seed(43)
    query = torch.randn(4, 2, 3, generator=generator, requires_grad=True)
    key = torch.randn(4, 2, 3, generator=generator, requires_grad=True)
    value = torch.randn(4, 2, 3, generator=generator, requires_grad=True)
    kwargs = {
        "plan": plan,
        "projection_matrix": torch.randn(5, 3, generator=generator),
        "query_feature_map": _official_softmax_feature_map,
        "tau": 0.25,
        "numerical_stabilizer": 1e-6,
    }
    baseline = factorized_graph_attention(query, key, value, **kwargs)
    perturbed_query = query.detach().clone()
    perturbed_key = key.detach().clone()
    perturbed_value = value.detach().clone()
    perturbed_query[disallowed_node] += 1_000.0
    perturbed_key[disallowed_node] -= 1_000.0
    perturbed_value[disallowed_node] += 1_000.0
    perturbed = factorized_graph_attention(
        perturbed_query,
        perturbed_key,
        perturbed_value,
        **kwargs,
    )
    torch.testing.assert_close(
        perturbed[target_node],
        baseline[target_node],
        rtol=0.0,
        atol=0.0,
    )
    gradients = torch.autograd.grad(
        baseline[target_node].sum(),
        (query, key, value),
    )
    for gradient in gradients:
        assert torch.equal(
            gradient[disallowed_node],
            torch.zeros_like(gradient[disallowed_node]),
        )


def test_complete_current_key_and_value_have_zero_source_influence() -> None:
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
        torch.empty((2, 0), dtype=torch.long),
        topological_order=torch.arange(4, dtype=torch.long),
        graph_ptr=torch.tensor([0, 4], dtype=torch.long),
    )
    query = torch.randn(4, 2, 3, requires_grad=True)
    key = torch.randn(4, 2, 3, requires_grad=True)
    value = torch.randn(4, 2, 3, requires_grad=True)
    output = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=torch.randn(5, 3),
        query_feature_map=_official_softmax_feature_map,
        tau=0.25,
        numerical_stabilizer=1e-6,
    )
    query_gradient, key_gradient, value_gradient = torch.autograd.grad(
        output[2].sum(),
        (query, key, value),
    )
    assert torch.count_nonzero(query_gradient[2]) > 0
    assert torch.equal(key_gradient[2], torch.zeros_like(key_gradient[2]))
    assert torch.equal(value_gradient[2], torch.zeros_like(value_gradient[2]))


def test_complete_streamed_prefix_matches_fresh_official_pools_stably() -> None:
    order = torch.tensor([2, 0, 4, 1, 3], dtype=torch.long)
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
        torch.empty((2, 0), dtype=torch.long),
        topological_order=order,
        graph_ptr=torch.tensor([0, 5], dtype=torch.long),
    )
    generator = torch.Generator().manual_seed(45)
    query = torch.randn(5, 2, 2, generator=generator, requires_grad=True)
    ordered_key = torch.tensor(
        [
            [[-1.0, 0.25], [0.5, -0.75]],
            [[0.0, -0.25], [1.0, 0.25]],
            [[1.0, 0.5], [1.5, -0.5]],
            [[2.0, -0.5], [2.0, 0.75]],
            [[3.0, 0.75], [2.5, -0.25]],
        ]
    )
    key = torch.zeros_like(ordered_key).index_copy(0, order, ordered_key)
    key.requires_grad_()
    value = torch.randn(5, 2, 2, generator=generator, requires_grad=True)
    projection = torch.tensor(
        [[32.0, 0.0], [-24.0, 8.0], [0.0, 28.0]],
    )
    optimized = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=projection,
        query_feature_map=_pinned_dagformer_module().softmax_kernel_transformation,
        tau=1.0,
        numerical_stabilizer=1e-6,
    )
    ordered_reference = [torch.zeros_like(value[0])]
    for position in range(1, int(order.numel())):
        destination = order[position : position + 1]
        predecessors = order[:position]
        ordered_reference.append(
            _pinned_full_pool_attention(
                query.index_select(0, destination),
                key.index_select(0, predecessors),
                value.index_select(0, predecessors),
                projection_matrix=projection,
                tau=1.0,
                numerical_stabilizer=1e-6,
            ).squeeze(0)
        )
    reference = torch.zeros_like(optimized).index_copy(
        0,
        order,
        torch.stack(ordered_reference, dim=0),
    )

    assert torch.isfinite(optimized).all()
    torch.testing.assert_close(optimized, reference, rtol=5e-5, atol=5e-6)
    optimized.square().sum().backward()
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_complete_dag_repetition_keeps_exclusive_graph_local_prefixes() -> None:
    plan = repeat_factorized_attention_plan(
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        edge_index=torch.empty((2, 0), dtype=torch.long),
        topological_order=torch.tensor([2, 0, 1], dtype=torch.long),
        num_nodes_per_graph=3,
        num_graphs=2,
        device=torch.device("cpu"),
    )
    assert int(plan.edge_index.shape[1]) == 0
    assert torch.equal(
        plan.topological_order,
        torch.tensor([2, 0, 1, 5, 3, 4], dtype=torch.long),
    )
    assert torch.equal(plan.graph_ptr, torch.tensor([0, 3, 6], dtype=torch.long))
    assert _allowed_sources(plan, num_nodes=6) == [
        [2],
        [2, 0],
        [],
        [5],
        [5, 3],
        [],
    ]


def test_observed_plan_repetition_removes_self_loops_like_quadratic_backend() -> None:
    plan = repeat_factorized_attention_plan(
        graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
        edge_index=torch.tensor([[0, 1], [0, 2]], dtype=torch.long),
        topological_order=None,
        num_nodes_per_graph=3,
        num_graphs=2,
        device=torch.device("cpu"),
    )
    assert torch.equal(
        plan.edge_index,
        torch.tensor([[1, 4], [2, 5]], dtype=torch.long),
    )
    with pytest.raises(ValueError, match="self-loop-free"):
        FactorizedAttentionPlan(
            GRAPH_CONNECTIVITY_OBSERVED,
            torch.tensor([[0], [0]], dtype=torch.long),
        ).validate(num_nodes=1)


@pytest.mark.parametrize(
    ("plan", "num_nodes", "message"),
    [
        pytest.param(
            FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_OBSERVED,
                torch.tensor([[0], [3]], dtype=torch.long),
            ),
            3,
            "outside",
            id="out-of-range-edge-index",
        ),
        pytest.param(
            FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_OBSERVED,
                torch.empty((2, 0), dtype=torch.long),
                graph_ptr=torch.tensor([0, 2, 1, 3], dtype=torch.long),
            ),
            3,
            "nondecreasing",
            id="nonmonotone-graph-ptr",
        ),
        pytest.param(
            FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_COMPLETE_DAG,
                torch.empty((2, 0), dtype=torch.long),
                topological_order=torch.tensor([0, 1, 1], dtype=torch.long),
                graph_ptr=torch.tensor([0, 3], dtype=torch.long),
            ),
            3,
            "permutation",
            id="non-permutation-complete-order",
        ),
        pytest.param(
            FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_COMPLETE_DAG,
                torch.empty((2, 0), dtype=torch.long),
                topological_order=torch.tensor([0, 2, 1, 3], dtype=torch.long),
                graph_ptr=torch.tensor([0, 2, 4], dtype=torch.long),
            ),
            4,
            "graph's nodes",
            id="cross-segment-complete-order",
        ),
        pytest.param(
            FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_OBSERVED,
                torch.tensor([[0], [2]], dtype=torch.long),
                graph_ptr=torch.tensor([0, 2, 4], dtype=torch.long),
            ),
            4,
            "cross-graph",
            id="cross-graph-observed-edge",
        ),
        pytest.param(
            FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_NO_EDGES,
                torch.empty((2, 0), dtype=torch.long),
                graph_ptr=torch.tensor([0, 2], dtype=torch.long),
            ),
            3,
            "end at num_nodes",
            id="incomplete-graph-ptr",
        ),
    ],
)
def test_factorized_attention_plan_rejects_malformed_topology(
    plan: FactorizedAttentionPlan,
    num_nodes: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        plan.validate(num_nodes=num_nodes)


@pytest.mark.parametrize(
    ("num_nodes", "message"),
    [
        pytest.param(True, "must be an integer", id="boolean"),
        pytest.param(3.5, "must be an integer", id="fractional"),
        pytest.param(-1, "non-negative", id="negative"),
    ],
)
def test_factorized_attention_plan_rejects_invalid_node_counts(
    num_nodes: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        FactorizedAttentionPlan(
            GRAPH_CONNECTIVITY_NO_EDGES,
            torch.empty((2, 0), dtype=torch.long),
        ).validate(num_nodes=num_nodes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param(
            {"num_nodes_per_graph": 3.5, "num_graphs": 2},
            "must be integers",
            id="fractional-node-count",
        ),
        pytest.param(
            {"num_nodes_per_graph": 3, "num_graphs": True},
            "must be integers",
            id="boolean-graph-count",
        ),
    ],
)
def test_repeat_factorized_plan_rejects_lossy_count_coercion(
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        repeat_factorized_attention_plan(
            graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
            edge_index=torch.tensor([[0], [1]], dtype=torch.long),
            topological_order=None,
            device=torch.device("cpu"),
            **kwargs,  # type: ignore[arg-type]
        )


def test_repeat_factorized_plan_rejects_non_long_topology_metadata() -> None:
    with pytest.raises(ValueError, match="edge_index must use torch.long"):
        repeat_factorized_attention_plan(
            graph_connectivity=GRAPH_CONNECTIVITY_OBSERVED,
            edge_index=torch.tensor([[0.0], [1.0]]),
            topological_order=None,
            num_nodes_per_graph=2,
            num_graphs=1,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="topological order"):
        repeat_factorized_attention_plan(
            graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
            edge_index=torch.empty((2, 0), dtype=torch.long),
            topological_order=torch.tensor([0.0, 1.0]),
            num_nodes_per_graph=2,
            num_graphs=1,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize(
    ("graph_connectivity", "edge_index", "topological_order", "message"),
    [
        pytest.param(
            GRAPH_CONNECTIVITY_OBSERVED,
            torch.tensor([[2], [2]], dtype=torch.long),
            None,
            "outside",
            id="out-of-range-self-loop-before-filtering",
        ),
        pytest.param(
            GRAPH_CONNECTIVITY_NO_EDGES,
            torch.tensor([[0], [1]], dtype=torch.long),
            None,
            "empty base edge_index",
            id="no-edge-nonempty-topology",
        ),
        pytest.param(
            GRAPH_CONNECTIVITY_COMPLETE_DAG,
            torch.tensor([[0], [1]], dtype=torch.long),
            torch.tensor([0, 1], dtype=torch.long),
            "empty base edge_index",
            id="complete-dag-materialized-topology",
        ),
        pytest.param(
            GRAPH_CONNECTIVITY_OBSERVED,
            torch.tensor([[0], [1]], dtype=torch.long),
            torch.tensor([0, 1], dtype=torch.long),
            "do not use a topological order",
            id="observed-extraneous-order",
        ),
    ],
)
def test_repeat_factorized_plan_rejects_inconsistent_base_topology(
    graph_connectivity: str,
    edge_index: torch.Tensor,
    topological_order: torch.Tensor | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        repeat_factorized_attention_plan(
            graph_connectivity=graph_connectivity,
            edge_index=edge_index,
            topological_order=topological_order,
            num_nodes_per_graph=2,
            num_graphs=1,
            device=torch.device("cpu"),
        )


def test_factorized_attention_validates_manual_plan_before_feature_map() -> None:
    def unexpected_feature_map(*_args, **_kwargs):
        pytest.fail("feature map must not run before plan validation")

    values = torch.zeros(2, 1, 2)
    with pytest.raises(ValueError, match="outside"):
        factorized_graph_attention(
            values,
            values,
            values,
            plan=FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_OBSERVED,
                torch.tensor([[0], [2]], dtype=torch.long),
            ),
            projection_matrix=torch.eye(2),
            query_feature_map=unexpected_feature_map,
            tau=1.0,
            numerical_stabilizer=1e-6,
        )


@pytest.mark.parametrize(
    ("tau", "numerical_stabilizer", "message"),
    [
        pytest.param(True, 1e-6, "finite positive", id="boolean-tau"),
        pytest.param("1.0", 1e-6, "finite positive", id="string-tau"),
        pytest.param(1.0, True, "finite and non-negative", id="boolean-epsilon"),
        pytest.param(1.0, "1e-6", "finite and non-negative", id="string-epsilon"),
    ],
)
def test_factorized_attention_rejects_lossy_scalars_before_feature_map(
    tau: object,
    numerical_stabilizer: object,
    message: str,
) -> None:
    def unexpected_feature_map(*_args, **_kwargs):
        pytest.fail("feature map must not run before scalar validation")

    values = torch.zeros(2, 1, 2)
    with pytest.raises(ValueError, match=message):
        factorized_graph_attention(
            values,
            values,
            values,
            plan=FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_OBSERVED,
                torch.tensor([[0], [1]], dtype=torch.long),
            ),
            projection_matrix=torch.eye(2),
            query_feature_map=unexpected_feature_map,
            tau=tau,  # type: ignore[arg-type]
            numerical_stabilizer=numerical_stabilizer,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        pytest.param(
            torch.zeros(2, 1, 2, dtype=torch.int64),
            torch.zeros(2, 1, 2),
            "floating-point",
            id="integer-key",
        ),
        pytest.param(
            torch.zeros(2, 1, 2, dtype=torch.float64),
            torch.zeros(2, 1, 2),
            "share one dtype",
            id="mixed-key-dtype",
        ),
        pytest.param(
            torch.zeros(2, 1, 2),
            torch.zeros(2, 1, 2, dtype=torch.float64),
            "share one dtype",
            id="mixed-value-dtype",
        ),
    ],
)
def test_factorized_attention_rejects_unsafe_dtype_combinations(
    key: torch.Tensor,
    value: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        factorized_graph_attention(
            torch.zeros(2, 1, 2),
            key,
            value,
            plan=FactorizedAttentionPlan(
                GRAPH_CONNECTIVITY_NO_EDGES,
                torch.empty((2, 0), dtype=torch.long),
            ),
            projection_matrix=torch.eye(2),
            query_feature_map=_official_softmax_feature_map,
            tau=1.0,
            numerical_stabilizer=1e-6,
        )


@pytest.mark.parametrize(
    ("edge_index", "relation_type", "message"),
    [
        pytest.param(
            torch.tensor([[0], [3]], dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
            "edge-index validation",
            id="out-of-range-node",
        ),
        pytest.param(
            torch.tensor([[0], [1]], dtype=torch.long),
            torch.tensor([3], dtype=torch.long),
            "relation-type validation",
            id="out-of-range-relation",
        ),
    ],
)
def test_relation_layer_rejects_out_of_bounds_sparse_metadata(
    edge_index: torch.Tensor,
    relation_type: torch.Tensor,
    message: str,
) -> None:
    layer = HeterographRelationMessagePassingLayer(hidden_dim=2)
    with pytest.raises(ValueError, match=message):
        layer(torch.zeros(3, 2), edge_index, relation_type)


def test_relation_layer_rejects_cross_segment_complete_order() -> None:
    layer = HeterographRelationMessagePassingLayer(hidden_dim=2)
    with pytest.raises(ValueError, match="graph's nodes"):
        layer(
            torch.zeros(4, 2),
            torch.empty((2, 0), dtype=torch.long),
            torch.empty((0,), dtype=torch.long),
            topological_order=torch.tensor([0, 2, 1, 3], dtype=torch.long),
            graph_ptr=torch.tensor([0, 2, 4], dtype=torch.long),
        )


def test_sparse_relation_addition_promotes_before_low_precision_accumulation() -> None:
    source = torch.tensor([1.0], dtype=torch.bfloat16)
    target = torch.tensor([2.0**-8], dtype=torch.bfloat16)

    accumulated = _accumulate_relation_projection_messages(
        source,
        target,
        accumulation_dtype=torch.float32,
    )

    assert accumulated.dtype == torch.float32
    assert accumulated.item() == 1.0 + 2.0**-8
    assert (source + target).float().item() == 1.0


def test_feature_map_normalization_is_isolated_across_graph_boundaries() -> None:
    plan = repeat_factorized_attention_plan(
        graph_connectivity=GRAPH_CONNECTIVITY_COMPLETE_DAG,
        edge_index=torch.empty((2, 0), dtype=torch.long),
        topological_order=torch.tensor([0, 1, 2], dtype=torch.long),
        num_nodes_per_graph=3,
        num_graphs=2,
        device=torch.device("cpu"),
    )
    query = torch.randn(6, 1, 2)
    key = torch.randn(6, 1, 2)
    value = torch.randn(6, 1, 2)
    kwargs = {
        "plan": plan,
        "projection_matrix": torch.eye(2),
        "query_feature_map": _official_softmax_feature_map,
        "tau": 1.0,
        "numerical_stabilizer": 1e-6,
    }
    baseline = factorized_graph_attention(query, key, value, **kwargs)
    perturbed_key = key.clone()
    perturbed_key[3:] += 100.0
    perturbed_value = value.clone()
    perturbed_value[3:] -= 100.0
    perturbed = factorized_graph_attention(
        query,
        perturbed_key,
        perturbed_value,
        **kwargs,
    )
    torch.testing.assert_close(perturbed[:3], baseline[:3])


def test_complete_dag_relation_prefix_matches_explicit_all_pairs() -> None:
    layer = HeterographRelationMessagePassingLayer(hidden_dim=4)
    hidden = torch.randn(6, 4)
    order = torch.tensor([2, 0, 1, 5, 3, 4], dtype=torch.long)
    graph_ptr = torch.tensor([0, 3, 6], dtype=torch.long)
    edges: list[tuple[int, int]] = []
    for segment in (order[:3].tolist(), order[3:].tolist()):
        edges.extend(
            (int(src), int(dst))
            for position, dst in enumerate(segment)
            for src in segment[:position]
        )
    edge_index = torch.tensor(edges, dtype=torch.long).transpose(0, 1)
    relation_type = torch.full(
        (int(edge_index.shape[1]),),
        RELATION_NEXT_EDGE,
        dtype=torch.long,
    )
    explicit = layer(hidden, edge_index, relation_type)
    implicit = layer(
        hidden,
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((0,), dtype=torch.long),
        topological_order=order,
        graph_ptr=graph_ptr,
    )
    torch.testing.assert_close(implicit, explicit, rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.float32, id="float32"),
        pytest.param(torch.float16, id="float16"),
        pytest.param(torch.bfloat16, id="bfloat16"),
    ],
)
def test_complete_prefix_extreme_cuda_matches_fresh_float32_pools(
    dtype: torch.dtype,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    order = torch.tensor([2, 0, 3, 1], device=device, dtype=torch.long)
    plan = FactorizedAttentionPlan(
        GRAPH_CONNECTIVITY_COMPLETE_DAG,
        torch.empty((2, 0), device=device, dtype=torch.long),
        topological_order=order,
        graph_ptr=torch.tensor([0, 4], device=device, dtype=torch.long),
    )
    query = torch.tensor(
        [[[0.25, -0.5]], [[-0.75, 0.5]], [[0.5, 0.25]], [[1.0, -0.25]]],
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    ordered_key = torch.tensor(
        [[[-1.0, 0.25]], [[0.0, -0.25]], [[1.0, 0.5]], [[3.0, -0.5]]],
        device=device,
        dtype=dtype,
    )
    key = torch.zeros_like(ordered_key).index_copy(0, order, ordered_key)
    key.requires_grad_()
    value = torch.tensor(
        [[[1.0, -1.0]], [[2.0, 0.5]], [[-0.5, 1.5]], [[0.25, -2.0]]],
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    projection = torch.tensor(
        [[36.0, 0.0], [-28.0, 8.0], [0.0, 32.0]],
        device=device,
        dtype=dtype,
    )
    output = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=projection,
        query_feature_map=_pinned_dagformer_module().softmax_kernel_transformation,
        tau=1.0,
        numerical_stabilizer=1e-6,
    )
    ordered_reference = [torch.zeros_like(value[0], dtype=torch.float32)]
    for position in range(1, int(order.numel())):
        destination = order[position : position + 1]
        predecessors = order[:position]
        ordered_reference.append(
            _pinned_full_pool_attention(
                query.detach().float().index_select(0, destination),
                key.detach().float().index_select(0, predecessors),
                value.detach().float().index_select(0, predecessors),
                projection_matrix=projection.float(),
                tau=1.0,
                numerical_stabilizer=1e-6,
            ).squeeze(0)
        )
    reference = torch.zeros_like(output, dtype=torch.float32).index_copy(
        0,
        order,
        torch.stack(ordered_reference, dim=0),
    )
    tolerances = {
        torch.float32: (1e-4, 1e-5),
        torch.float16: (2e-3, 2e-3),
        torch.bfloat16: (2e-2, 2e-2),
    }
    rtol, atol = tolerances[dtype]

    assert output.dtype == dtype
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.float(), reference, rtol=rtol, atol=atol)
    output.float().square().sum().backward()
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.float32, id="float32"),
        pytest.param(torch.float16, id="float16"),
        pytest.param(torch.bfloat16, id="bfloat16"),
    ],
)
@pytest.mark.parametrize(
    "graph_connectivity",
    [
        pytest.param(GRAPH_CONNECTIVITY_OBSERVED, id="observed_connectivity"),
        pytest.param(GRAPH_CONNECTIVITY_COMPLETE_DAG, id="complete_dag"),
    ],
)
def test_factorized_attention_preserves_cuda_contract_and_gradients(
    dtype: torch.dtype,
    graph_connectivity: str,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    query = torch.randn(4, 2, 3, device=device, dtype=dtype, requires_grad=True)
    key = torch.randn_like(query, requires_grad=True)
    value = torch.randn_like(query, requires_grad=True)
    if graph_connectivity == GRAPH_CONNECTIVITY_OBSERVED:
        plan = FactorizedAttentionPlan(
            graph_connectivity,
            torch.tensor([[0, 1, 2], [1, 2, 3]], device=device, dtype=torch.long),
        )
    else:
        plan = FactorizedAttentionPlan(
            graph_connectivity,
            torch.empty((2, 0), device=device, dtype=torch.long),
            topological_order=torch.arange(4, device=device, dtype=torch.long),
            graph_ptr=torch.tensor([0, 4], device=device, dtype=torch.long),
        )
    output = factorized_graph_attention(
        query,
        key,
        value,
        plan=plan,
        projection_matrix=torch.eye(3, device=device, dtype=dtype),
        query_feature_map=_official_softmax_feature_map,
        tau=1.0,
        numerical_stabilizer=1e-6,
    )
    assert output.shape == value.shape
    assert output.dtype == dtype
    assert output.device == query.device
    assert torch.isfinite(output).all()
    output.float().square().sum().backward()
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert tensor.grad.dtype == dtype
        assert tensor.grad.device == tensor.device
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.float16, id="float16"),
        pytest.param(torch.bfloat16, id="bfloat16"),
    ],
)
@pytest.mark.parametrize(
    "graph_connectivity",
    [
        pytest.param(GRAPH_CONNECTIVITY_OBSERVED, id="observed_connectivity"),
        pytest.param(GRAPH_CONNECTIVITY_NO_EDGES, id="no_edges"),
        pytest.param(GRAPH_CONNECTIVITY_COMPLETE_DAG, id="complete_dag"),
    ],
)
def test_factorized_cuda_autocast_topologies_remain_finite(
    dtype: torch.dtype,
    graph_connectivity: str,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    if graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        query = torch.full((4, 2, 3), float("nan"), device=device).requires_grad_()
        key = torch.full((4, 2, 3), float("inf"), device=device).requires_grad_()
        value = torch.full((4, 2, 3), float("-inf"), device=device).requires_grad_()
        plan = FactorizedAttentionPlan(
            graph_connectivity,
            torch.empty((2, 0), device=device, dtype=torch.long),
        )
    else:
        query = torch.randn(4, 2, 3, device=device, requires_grad=True)
        key = torch.randn_like(query, requires_grad=True)
        value = torch.randn_like(query, requires_grad=True)
        if graph_connectivity == GRAPH_CONNECTIVITY_OBSERVED:
            plan = FactorizedAttentionPlan(
                graph_connectivity,
                torch.tensor(
                    [[0, 1, 2], [1, 2, 3]],
                    device=device,
                    dtype=torch.long,
                ),
            )
        else:
            plan = FactorizedAttentionPlan(
                graph_connectivity,
                torch.empty((2, 0), device=device, dtype=torch.long),
                topological_order=torch.arange(4, device=device, dtype=torch.long),
                graph_ptr=torch.tensor([0, 4], device=device, dtype=torch.long),
            )

    reference_inputs = tuple(
        tensor.detach().clone().requires_grad_() for tensor in (query, key, value)
    )
    reference_output = factorized_graph_attention(
        *reference_inputs,
        plan=plan,
        projection_matrix=torch.eye(3, device=device),
        query_feature_map=_official_softmax_feature_map,
        tau=_FACTORIZED_TEMPERATURE_TEST_VALUE,
        numerical_stabilizer=1e-6,
    )
    reference_gradients = torch.autograd.grad(
        reference_output.float().sum(),
        reference_inputs,
    )

    with torch.autocast(device_type="cuda", dtype=dtype):
        output = factorized_graph_attention(
            query,
            key,
            value,
            plan=plan,
            projection_matrix=torch.eye(3, device=device),
            query_feature_map=_official_softmax_feature_map,
            tau=_FACTORIZED_TEMPERATURE_TEST_VALUE,
            numerical_stabilizer=1e-6,
        )

    assert torch.isfinite(output).all()
    if graph_connectivity == GRAPH_CONNECTIVITY_NO_EDGES:
        assert torch.equal(output, torch.zeros_like(output))
    gradients = torch.autograd.grad(output.float().sum(), (query, key, value))
    torch.testing.assert_close(output, reference_output, rtol=0.0, atol=0.0)
    for gradient, reference_gradient in zip(
        gradients,
        reference_gradients,
        strict=True,
    ):
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(
            gradient,
            reference_gradient,
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.float16, id="float16"),
        pytest.param(torch.bfloat16, id="bfloat16"),
    ],
)
def test_complete_relation_prefix_uses_finite_cuda_gradients(dtype: torch.dtype) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    layer = HeterographRelationMessagePassingLayer(hidden_dim=4).to(
        device=device,
        dtype=dtype,
    )
    hidden = torch.randn(8, 4, device=device, dtype=dtype, requires_grad=True)
    order = torch.arange(8, device=device, dtype=torch.long)
    output = layer(
        hidden,
        torch.empty((2, 0), device=device, dtype=torch.long),
        torch.empty((0,), device=device, dtype=torch.long),
        topological_order=order,
        graph_ptr=torch.tensor([0, 8], device=device, dtype=torch.long),
    )
    assert output.dtype == dtype
    assert output.device == hidden.device
    assert torch.isfinite(output).all()
    output.float().square().sum().backward()
    assert hidden.grad is not None
    assert hidden.grad.dtype == dtype
    assert torch.isfinite(hidden.grad).all()
