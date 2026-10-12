"""Check MIB circuit selection and edge ROC evaluation against the upstream code."""

import math

import pytest
import torch

from mi.evaluation.interpbench_mib_cmd_cpr import (
    _eap_edge_names,
    _scored_eap_graph,
    evaluate_mib_structural_curve,
)


@pytest.mark.requires_data
@pytest.mark.parametrize("case_id", ["2", "4"])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("sampler", ["top_k", "greedy"])
@pytest.mark.parametrize("score_transform", ["identity", "absolute"])
def test_samplers_match_upstream_memberships_and_promoted_confusion(
    case_id, tied, sampler, score_transform
):
    from mi.data.interpbench import load_interpbench_task
    from mi.data.interpbench_case_adapter import load_interpbench_benchmark_case
    from mi.evaluation.official_interpbench_evaluation import (
        build_official_interpbench_model_context,
    )
    from mi.evaluation.official_mib_api import load_official_mib_api

    load_official_mib_api()
    task = load_interpbench_task(case_id, device="cpu")
    case = load_interpbench_benchmark_case(case_id, task=task)
    context = build_official_interpbench_model_context(
        case=case,
        ll_model=task.model,
        hl_ll_corr=case.get_correspondence(same_size=False),
        device="cpu",
    )
    generator = torch.Generator().manual_seed(42)
    scores = torch.randn(len(context.graph_data.edge_to_idx), generator=generator)
    if tied:
        scores = scores.round()
    actual = evaluate_mib_structural_curve(
        context, scores, sampler=sampler, score_transform=score_transform
    )
    reference = _scored_eap_graph(
        task.model, raw_scores=scores, graph_data=context.graph_data
    )
    names = _eap_edge_names(context.graph_data)
    for point in actual["points"]:
        count = math.ceil(point["fraction"] * len(reference.edges))
        if sampler == "greedy":
            reference.apply_greedy(count, absolute=score_transform == "absolute")
        else:
            reference.apply_topn(count, absolute=score_transform == "absolute")
        selected = {name for name, edge in reference.edges.items() if edge.in_graph}
        assert {names[i] for i in point["selected_raw_edge_indices"]} == selected
        masks = context.patch_model.new_prune_scores(init_val=0.0)
        for edge, index in context.graph_data.edge_to_idx.items():
            masks[edge.dest.module_name][edge.patch_idx] = float(
                names[index] in selected
            )
        circuit = context.api.build_circuit(context.patch_model, masks, threshold=0.5)
        expected = context.api.calculate_fpr_and_tpr(
            circuit,
            context.gt_circuit,
            context.full_circuit,
            promote_to_heads=True,
            verbose=False,
            print_summary=False,
        ).edges
        assert (point["fpr"], point["tpr"]) == (expected.fpr, expected.tpr)


def test_mapping_rejects_distinct_raw_edges_with_the_same_eap_name():
    from collections import namedtuple
    from types import SimpleNamespace

    Node = namedtuple("Node", "name")
    Edge = namedtuple("Edge", "src dest")
    edges = [Edge(Node("Resid Start"), Node(name)) for name in ("MLP 0", "m0.in")]
    with pytest.raises(ValueError, match="one-to-one"):
        _eap_edge_names(SimpleNamespace(edge_to_idx=dict(zip(edges, range(2)))))
