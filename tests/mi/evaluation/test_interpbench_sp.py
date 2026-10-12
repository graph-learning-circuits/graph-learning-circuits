import math
from types import SimpleNamespace

import pytest
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from mi.data.interpbench import PassthroughTokenizer
from mi.evaluation.interpbench_mib_cmd_cpr import interpbench_mib_behavior_metric
from mi.evaluation.interpbench_sp import (
    _logits,
    _parameters,
    evaluate_sp_gate_curve,
    fixed_sp_gates,
    load_sp_model,
    select_sp_gates,
    sp_fidelity,
    sp_gate_edges,
    sp_structural_circuit,
    sp_structural_curve,
    sp_validation_trajectory,
)
from mi.evaluation.mib_methods import patched_eap_runtime
from mi.evaluation.official_mib_api import load_official_mib_api


@pytest.fixture(params=[False, True])
def sp_case(request):
    from subnetwork_probing.masked_transformer import EdgeLevelMaskedTransformer
    from subnetwork_probing.train import NodeLevelMaskedTransformer

    torch.manual_seed(13)
    model = HookedTransformer(
        HookedTransformerConfig(
            n_layers=2,
            n_heads=2,
            d_model=8,
            d_head=4,
            d_mlp=12,
            n_ctx=4,
            d_vocab=7,
            act_fn="relu",
            device="cpu",
            use_attn_result=True,
            use_split_qkv_input=True,
            use_hook_mlp_in=True,
        )
    )
    model.tokenizer = PassthroughTokenizer()
    model.cfg.tokenizer_prepends_bos = True
    cls = EdgeLevelMaskedTransformer if request.param else NodeLevelMaskedTransformer
    masked = cls(model)
    logits = {
        name: torch.linspace(-2, 2, value.numel()).reshape_as(value)
        for name, value in _parameters(masked).items()
    }
    retained = {
        "method_id": f"subnetwork_probing_{'edgewise' if request.param else 'nodewise'}",
        "logits": logits,
        "beta": masked.beta,
        "gamma": masked.gamma,
        "zeta": masked.zeta,
        "parents": getattr(masked, "hook_point_to_parents", {}),
        "trajectory": {
            0: {name: value + 1 for name, value in logits.items()},
            100: logits,
        },
    }
    masked = load_sp_model(model, retained)
    clean = torch.randint(0, 7, (5, 4))
    clean[:, 0] = 0
    corrupt = (clean + 1) % 7
    corrupt[:, 0] = 0
    with torch.inference_mode():
        reference = model(clean)
    dataset = torch.utils.data.TensorDataset(clean, corrupt, reference)
    return SimpleNamespace(
        masked=masked,
        retained=retained,
        dataset=dataset,
        edgewise=request.param,
        metric=interpbench_mib_behavior_metric(case_name="numeric", categorical=False),
    )


def test_sp_fixed_masks_preserve_native_interventions(sp_case):
    case = sp_case
    masked = case.masked
    loader = torch.utils.data.DataLoader(case.dataset, batch_size=2)
    scores = _logits(masked)
    with fixed_sp_gates(masked, torch.ones_like(scores)):
        torch.testing.assert_close(
            sp_fidelity(masked, loader, case.metric), torch.zeros(5), atol=1e-10, rtol=0
        )
    names = list(_parameters(masked))
    if case.edgewise:
        q_name = "blocks.0.hook_q_input"
        assert masked.hook_point_to_parents[q_name][:2] == [
            "hook_embed",
            "hook_pos_embed",
        ]
    else:
        q_name = "blocks.0.attn.hook_q"
    offset = sum(
        _parameters(masked)[name].numel() for name in names[: names.index(q_name)]
    )
    selected = torch.ones_like(scores)
    selected[offset] = 0
    with fixed_sp_gates(masked, selected):
        assert masked.sample_mask(q_name).flatten()[0] == 0
        assert masked.sample_mask(q_name).flatten()[1] == 1
        assert torch.all(masked.sample_mask(q_name.replace("q", "k")) == 1)
        torch.manual_seed(4)
        first = sp_fidelity(masked, loader, case.metric)
        torch.manual_seed(99)
        torch.testing.assert_close(
            first, sp_fidelity(masked, loader, case.metric), rtol=0, atol=0
        )
        with fixed_sp_gates(masked, torch.ones_like(scores)):
            assert masked.sample_mask(q_name).flatten()[0] == 1
        assert masked.sample_mask(q_name).flatten()[0] == 0
    assert "sample_mask" not in vars(masked)


@pytest.mark.parametrize("sampler", ["top_k", "greedy"])
@pytest.mark.parametrize("score_transform", ["identity", "absolute"])
def test_sp_curve_uses_official_references_and_all_examples(
    sp_case, sampler, score_transform
):
    case = sp_case
    curves = [
        evaluate_sp_gate_curve(
            case.masked,
            dataloader=torch.utils.data.DataLoader(case.dataset, batch_size=size),
            metric=case.metric,
            sampler=sampler,
            score_transform=score_transform,
        )
        for size in (2, 5)
    ]
    assert curves[0]["faithfulnesses"] == pytest.approx(
        curves[1]["faithfulnesses"], abs=1e-6
    )
    assert curves[0]["faithfulnesses"][-1] == pytest.approx(1, abs=1e-6)
    namespace = load_official_mib_api().evaluate_area_under_curve.__globals__
    baseline = namespace["evaluate_baseline"]
    evaluate_graph = namespace["evaluate_graph"]
    graph = namespace["Graph"].from_model(case.masked.model)
    loader = torch.utils.data.DataLoader(case.dataset, batch_size=2)
    with patched_eap_runtime(case.masked.model):
        full = baseline(case.masked.model, loader, case.metric, quiet=True)
        graph.apply_topn(0, True)
        empty = evaluate_graph(
            case.masked.model,
            graph,
            loader,
            case.metric,
            quiet=True,
            intervention="patching",
            intervention_dataloader=None,
            optimal_ablation_path=None,
        )
    for curve in curves:
        assert curve["score_transform"] == score_transform
        assert curve["score_export"] == "native_logit"
        torch.testing.assert_close(torch.tensor(curve["baseline_example_scores"]), full)
        torch.testing.assert_close(torch.tensor(curve["empty_example_scores"]), empty)
        assert curve["empty_score"] == pytest.approx(empty.mean().item(), abs=1e-6)
        scores = torch.tensor(curve["circuit_example_scores"])
        assert scores.shape == (10, 5)
        faithful = (scores.mean(dim=1) - empty.mean()) / (full.mean() - empty.mean())
        assert curve["faithfulnesses"] == pytest.approx(faithful.tolist(), abs=1e-6)
        assert "counterfactual_score" not in curve
    if not case.edgewise:
        with fixed_sp_gates(case.masked, torch.zeros_like(_logits(case.masked))):
            off = sp_fidelity(
                case.masked,
                torch.utils.data.DataLoader(case.dataset, batch_size=5),
                case.metric,
            ).mean()
        assert abs(off.item() - empty.mean().item()) > 1e-5


def test_sp_reference_gap_can_be_small_and_nonzero(sp_case):
    case = sp_case

    def scaled_metric(*args):
        return case.metric(*args) * 1e-14

    curve = evaluate_sp_gate_curve(
        case.masked,
        dataloader=torch.utils.data.DataLoader(case.dataset, batch_size=2),
        metric=scaled_metric,
    )
    assert 0 < abs(curve["baseline_score"] - curve["empty_score"]) < 1e-12
    assert curve["faithfulnesses"][-1] == pytest.approx(1, abs=1e-6)


def test_sp_structural_conversion_and_trajectory_restore_state(sp_case):
    from circuits_benchmark.utils.circuit.circuit_eval import (
        build_from_acdc_correspondence,
    )
    from circuits_benchmark.utils.circuit.circuit_node import CircuitNode
    from circuits_benchmark.utils.circuit.prepare_circuit import (
        prepare_circuit_for_evaluation,
    )

    case = sp_case
    scores = _logits(case.masked)
    api = SimpleNamespace(build_from_acdc_correspondence=build_from_acdc_correspondence)
    with fixed_sp_gates(case.masked, torch.ones_like(scores)):
        full = sp_structural_circuit(case.masked, api)
    q_name = "blocks.0.hook_q_input" if case.edgewise else "blocks.0.attn.hook_q"
    names = list(_parameters(case.masked))
    offset = sum(
        _parameters(case.masked)[name].numel() for name in names[: names.index(q_name)]
    )
    selected = torch.ones_like(scores)
    selected[offset] = 0
    with fixed_sp_gates(case.masked, selected):
        circuit = sp_structural_circuit(case.masked, api)
    if case.edgewise:
        removed = {(CircuitNode("hook_embed"), CircuitNode(q_name, 0))}
    else:
        removed = {
            edge
            for edge in full.edges
            if edge[1]
            in {
                CircuitNode(q_name, 0),
                CircuitNode("blocks.0.hook_q_input", 0),
            }
        }
    assert removed
    assert set(circuit.edges) == set(full.edges) - removed
    assert set(prepare_circuit_for_evaluation(circuit).edges) == set(
        prepare_circuit_for_evaluation(full).edges
    )
    state = torch.random.get_rng_state()
    rows = sp_validation_trajectory(
        case.masked,
        case.retained,
        dataloader=torch.utils.data.DataLoader(case.dataset, batch_size=2),
        metric=case.metric,
    )
    assert torch.equal(state, torch.random.get_rng_state())
    assert [row["epoch"] for row in rows] == [0, 100]
    for name, value in _parameters(case.masked).items():
        assert torch.equal(value, case.retained["logits"][name])


@pytest.mark.parametrize("sampler", ["top_k", "greedy"])
@pytest.mark.parametrize("score_transform", ["identity", "absolute"])
def test_sp_budgets_use_native_masks_and_official_promotion(
    sp_case, sampler, score_transform
):
    from mi.evaluation.official_interpbench_api import (
        load_official_interpbench_structural_api,
    )

    case = sp_case
    api = load_official_interpbench_structural_api()
    scores = torch.cat(
        [value.flatten().double() for value in _parameters(case.masked).values()]
    )
    with fixed_sp_gates(case.masked, torch.ones_like(scores)):
        full = sp_structural_circuit(case.masked, api)
    with fixed_sp_gates(case.masked, (scores >= 0).double()):
        ground_truth = sp_structural_circuit(case.masked, api)
    context = SimpleNamespace(api=api, full_circuit=full, gt_circuit=ground_truth)
    result = sp_structural_curve(
        case.masked,
        context,
        sampler=sampler,
        score_transform=score_transform,
    )
    assert result["score_transform"] == score_transform
    assert len(result["points"]) == 10
    for point in result["points"]:
        indices = point["selected_gate_indices"]
        assert len(indices) <= math.ceil(point["fraction"] * scores.numel())
        mask = torch.zeros_like(scores)
        mask[indices] = 1
        with fixed_sp_gates(case.masked, mask):
            circuit = sp_structural_circuit(case.masked, api)
        expected = api.calculate_fpr_and_tpr(
            circuit, ground_truth, full, promote_to_heads=True, print_summary=False
        ).edges
        assert (point["fpr"], point["tpr"]) == (expected.fpr, expected.tpr)
        if not case.edgewise:
            assert torch.equal(
                select_sp_gates(
                    case.masked,
                    point["requested_count"],
                    sampler="top_k",
                    score_transform=score_transform,
                ),
                select_sp_gates(
                    case.masked,
                    point["requested_count"],
                    sampler="greedy",
                    score_transform=score_transform,
                ),
            )


@pytest.mark.parametrize("score_transform", ["identity", "absolute"])
def test_edge_sp_greedy_reuses_official_single_input_frontier(score_transform):
    from eap.graph import Graph
    from subnetwork_probing.masked_transformer import (
        CircuitStartingPointType,
        create_mask_parameters_and_forward_cache_hook_points,
    )

    _, parents, _, parameters = create_mask_parameters_and_forward_cache_hook_points(
        circuit_start_type=CircuitStartingPointType.RESID_PRE,
        num_heads=2,
        num_layers=2,
        device="cpu",
        mask_init_constant=0.0,
        attn_only=False,
    )
    masked = SimpleNamespace(
        model=SimpleNamespace(cfg=SimpleNamespace(n_heads=2)),
        hook_point_to_parents=parents,
        _mask_parameter_dict=parameters,
    )
    endpoints = sp_gate_edges(masked)
    scores = (
        torch.randperm(
            len(endpoints), generator=torch.Generator().manual_seed(17)
        ).double()
        - len(endpoints) // 2
    )
    offset = 0
    graph = Graph.from_model(
        {"n_layers": 2, "n_heads": 2, "parallel_attn_mlp": False, "attn_only": False}
    )
    names = []
    for hook, parameter in _parameters(masked).items():
        with torch.no_grad():
            parameter.copy_(
                scores[offset : offset + parameter.numel()].reshape_as(parameter)
            )
        for index in range(parameter.numel()):
            source, target = endpoints[offset + index]
            source = "input" if source == "hook_embed" else source
            suffix = f"<{hook.split('hook_')[1][0]}>" if "_input" in hook else ""
            name = f"{source}->{target}{suffix}"
            names.append(name)
            graph.edges[name].score = float(scores[offset + index])
        offset += parameter.numel()
    for count in (0, 1, 7, len(endpoints) // 2, len(endpoints)):
        graph.apply_greedy(count, absolute=score_transform == "absolute")
        actual = select_sp_gates(
            masked, count, sampler="greedy", score_transform=score_transform
        )
        assert actual.bool().tolist() == [
            bool(graph.edges[name].in_graph) for name in names
        ]


@pytest.mark.parametrize("sp_case", [True], indirect=True)
@pytest.mark.parametrize("source", ["hook_embed", "hook_pos_embed"])
@pytest.mark.parametrize("letter", ["q", "k", "v"])
def test_edge_sp_preserves_native_source_and_head_path(sp_case, source, letter):
    from circuits_benchmark.utils.circuit.circuit_node import CircuitNode

    from mi.evaluation.official_interpbench_api import (
        load_official_interpbench_structural_api,
    )

    masked = sp_case.masked
    parameters = _parameters(masked)
    hook = f"blocks.0.hook_{letter}_input"
    output = f"blocks.{masked.model.cfg.n_layers - 1}.hook_resid_post"
    root_row = masked.hook_point_to_parents[hook].index(source)
    output_row = (
        2 + 1
    )  # Rows 0 and 1 are the embeddings, and rows 2 and 3 are heads 0 and 1.
    with torch.no_grad():
        for value in parameters.values():
            value.fill_(-100)
        parameters[hook][root_row, 1] = 99
        parameters[output][output_row, 0] = 100
        parameters["blocks.1.hook_mlp_in"][0, 0] = 101
    api = load_official_interpbench_structural_api()
    expected = {
        (CircuitNode(source), CircuitNode(hook, 1)),
        (CircuitNode("blocks.0.attn.hook_result", 1), CircuitNode(output)),
    }
    for sampler, count in (("greedy", 2), ("top_k", 3)):
        selected = select_sp_gates(masked, count, sampler=sampler)
        assert int(selected.sum()) == 2
        with fixed_sp_gates(masked, selected):
            circuit = sp_structural_circuit(masked, api)
        assert expected <= set(circuit.edges)
        assert not any(
            edge[1] == CircuitNode("blocks.1.hook_mlp_in") for edge in circuit.edges
        )
