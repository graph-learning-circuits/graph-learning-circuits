from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# conftest.py adds submodules/auto-circuit to sys.path
from auto_circuit.types import DestNode, Edge, PruneScores, SrcNode
from auto_circuit.utils.graph_utils import patchable_model
from auto_circuit.model_utils.tracr_model_utils import get_tracr_model

import mi.graphs.from_auto_circuit as from_auto_circuit
from mi.graphs.from_auto_circuit import (
    CircuitGraphBuilder,
    CircuitGraphData,
    NodeType,
    format_auto_graph_node_name,
    get_node_type,
    prune_scores_to_edge_labels,
    edge_labels_to_prune_scores,
)
from mi.graphs.feature_schema import (
    NODE_DIM,
    EDGE_DIM,
    get_dims,
)
from mi.graphs.raw_graph_artifact import raw_graph_artifact_hash
from tests.mi.graphs.canonical_ordering_probe import (
    build_ordering_fixture_graph,
    canonical_ordering_fixture,
    fixture_raw_graph_payload,
)


def _assert_graph_data_equal(
    actual: CircuitGraphData,
    expected: CircuitGraphData,
) -> None:
    assert actual.src_nodes == expected.src_nodes
    assert actual.dest_nodes == expected.dest_nodes
    assert actual.nodes == expected.nodes
    assert list(actual.node_to_idx.items()) == list(expected.node_to_idx.items())
    assert list(actual.edge_to_idx.items()) == list(expected.edge_to_idx.items())
    assert list(actual.idx_to_edge.items()) == list(expected.idx_to_edge.items())
    assert actual.node_names == expected.node_names
    assert [
        actual.idx_to_edge[index].seq_idx for index in range(actual.num_edges)
    ] == [expected.idx_to_edge[index].seq_idx for index in range(expected.num_edges)]
    assert torch.equal(actual.data.x, expected.data.x)
    assert torch.equal(actual.data.edge_index, expected.data.edge_index)
    assert torch.equal(actual.data.edge_attr, expected.data.edge_attr)
    assert torch.equal(actual.data.y, expected.data.y)


def _assert_unequal_values_have_unique_keys(values, key_fn) -> None:
    for left, right in combinations(values, 2):
        assert left != right
        assert key_fn(left) != key_fn(right)
    assert len({key_fn(value) for value in values}) == len(values)


def test_semantic_order_keys_do_not_collide_for_unequal_objects():
    source = SrcNode(
        name="shared node",
        module_name="writers.base",
        layer=1,
        src_idx=0,
    )
    source_variants = (
        source,
        replace(source, name="other node"),
        replace(source, module_name="writers.other"),
        replace(source, layer=2),
        replace(source, head_idx=0),
        replace(source, head_dim=0),
        replace(source, weight=""),
        replace(source, weight_head_dim=0),
        replace(source, src_idx=1),
    )
    destination = DestNode(
        name="shared node",
        module_name="readers.base",
        layer=2,
        min_src_idx=0,
    )
    destination_variants = (
        destination,
        replace(destination, name="other node"),
        replace(destination, module_name="readers.other"),
        replace(destination, layer=3),
        replace(destination, head_idx=0),
        replace(destination, head_dim=0),
        replace(destination, weight=""),
        replace(destination, weight_head_dim=0),
        replace(destination, min_src_idx=1),
    )
    edges = (
        Edge(source, destination, seq_idx=None),
        Edge(source, destination, seq_idx=0),
        Edge(source, destination, seq_idx=1),
        Edge(source_variants[2], destination, seq_idx=None),
        Edge(source, destination_variants[2], seq_idx=None),
    )
    edge_order_key = from_auto_circuit._build_edge_order_key(
        sorted(source_variants, key=from_auto_circuit._src_node_order_key),
        sorted(destination_variants, key=from_auto_circuit._dest_node_order_key),
    )

    _assert_unequal_values_have_unique_keys(
        source_variants,
        from_auto_circuit._src_node_order_key,
    )
    _assert_unequal_values_have_unique_keys(
        destination_variants,
        from_auto_circuit._dest_node_order_key,
    )
    _assert_unequal_values_have_unique_keys(edges, edge_order_key)
    assert source.name == source_variants[2].name
    assert destination.name == destination_variants[2].name
    assert len({edge.name for edge in edges}) == 1
    assert from_auto_circuit._src_node_order_key(source) != (
        from_auto_circuit._src_node_order_key(source_variants[4])
    )
    assert from_auto_circuit._dest_node_order_key(destination) != (
        from_auto_circuit._dest_node_order_key(destination_variants[4])
    )
    assert edge_order_key(edges[0]) != edge_order_key(edges[1])


def test_build_is_stable_across_same_process_collection_permutations():
    fixture = canonical_ordering_fixture()
    baseline = build_ordering_fixture_graph(
        fixture,
        source_order=(0, 1, 2),
        destination_order=(0, 1),
        edge_order=(0, 1, 2, 3, 4),
    )
    baseline_hash = raw_graph_artifact_hash(
        fixture_raw_graph_payload(baseline, fixture)
    )
    assert baseline.src_nodes == list(fixture.sources)
    assert baseline.dest_nodes == list(fixture.destinations)
    assert [
        (
            baseline.idx_to_edge[index].src.module_name,
            baseline.idx_to_edge[index].dest.module_name,
            baseline.idx_to_edge[index].seq_idx,
        )
        for index in range(baseline.num_edges)
    ] == [
        ("writers.alpha", "readers.alpha", None),
        ("writers.alpha", "readers.alpha", 0),
        ("writers.beta", "readers.alpha", None),
        ("writers.alpha", "readers.alpha", 1),
        ("writers.gamma", "readers.beta", None),
    ]
    permutations = (
        ((2, 0, 1), (0, 1), (0, 1, 2, 3, 4)),
        ((0, 1, 2), (1, 0), (0, 1, 2, 3, 4)),
        ((0, 1, 2), (0, 1), (4, 2, 0, 3, 1)),
        ((1, 2, 0), (1, 0), (1, 4, 3, 0, 2)),
    )

    for source_order, destination_order, edge_order in permutations:
        actual = build_ordering_fixture_graph(
            fixture,
            source_order=source_order,
            destination_order=destination_order,
            edge_order=edge_order,
        )
        _assert_graph_data_equal(actual, baseline)
        assert raw_graph_artifact_hash(
            fixture_raw_graph_payload(actual, fixture)
        ) == baseline_hash


def test_build_keeps_source_as_shared_logical_node_representative(monkeypatch):
    source = SrcNode(
        name="source representative",
        module_name="shared.module",
        layer=2,
        head_idx=0,
        src_idx=0,
    )
    destination = DestNode(
        name="destination representative",
        module_name="shared.module",
        layer=1,
        head_idx=0,
        min_src_idx=0,
    )
    edge = Edge(source, destination)
    monkeypatch.setattr(
        from_auto_circuit,
        "resolve_auto_write_matrix",
        lambda _model, _node: torch.eye(2),
    )
    monkeypatch.setattr(
        from_auto_circuit,
        "resolve_auto_read_matrix",
        lambda _model, _node: torch.eye(2),
    )

    graph_data = CircuitGraphBuilder().build(
        SimpleNamespace(srcs={source}, dests={destination}, edges={edge})
    )

    assert graph_data.nodes == [source]
    assert graph_data.node_to_idx == {("shared.module", 0): 0}
    assert torch.equal(graph_data.data.edge_index, torch.tensor([[0], [0]]))


def test_build_is_stable_across_python_hash_seeds():
    repo_root = Path(__file__).resolve().parents[3]
    probe_path = repo_root / "tests" / "mi" / "graphs" / "canonical_ordering_probe.py"
    required_python_paths = [
        (probe_path, repo_root),
        (repo_root / "src" / "mi" / "__init__.py", repo_root / "src"),
        (
            repo_root
            / "submodules"
            / "auto-circuit"
            / "auto_circuit"
            / "types.py",
            repo_root / "submodules" / "auto-circuit",
        ),
        (
            repo_root
            / "submodules"
            / "mib-circuit-track"
            / "EAP-IG"
            / "src"
            / "eap"
            / "__init__.py",
            repo_root / "submodules" / "mib-circuit-track" / "EAP-IG" / "src",
        ),
    ]
    missing = [
        str(marker) for marker, _ in required_python_paths if not marker.is_file()
    ]
    assert not missing, f"Required initialized dependency files are missing: {missing}"
    python_path = os.pathsep.join(
        str(python_path) for _, python_path in required_python_paths
    )
    results = []
    for seed in ("0", "1", "2", "42"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        env["MI_MEMORY_PROFILE"] = "0"
        env["MI_PROFILE"] = "0"
        env["MI_PROFILE_EVENTS"] = "0"
        env["PYTHONPATH"] = python_path
        completed = subprocess.run(
            [sys.executable, str(probe_path)],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr
        results.append(json.loads(completed.stdout.strip().splitlines()[-1]))

    assert len({json.dumps(result, sort_keys=True) for result in results}) == 1


@pytest.fixture
def tracr_reverse_model():
    model, _ = get_tracr_model("reverse", device="cpu")
    return model


@pytest.fixture
def tracr_patchable_model(tracr_reverse_model):
    model = patchable_model(
        tracr_reverse_model,
        factorized=True,
        slice_output="not_first_seq",  # Tracr needs this for proper evaluation
        seq_len=6,  # Tracr reverse has fixed sequence length (5 + BOS)
        separate_qkv=True,
        device="cpu",
    )
    return model


class TestCircuitGraphBuilder:

    def test_build_creates_valid_graph(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Check basic structure
        assert graph_data.num_nodes > 0
        assert graph_data.num_edges > 0

        # Check data object
        data = graph_data.data
        assert data.x is not None
        assert data.edge_index is not None
        assert data.edge_attr is not None

        # Check shapes
        assert data.x.shape[0] == graph_data.num_nodes
        assert data.edge_index.shape[0] == 2
        assert data.edge_index.shape[1] == graph_data.num_edges
        assert data.edge_attr.shape[0] == graph_data.num_edges

    def test_node_features_shape_matches_schema(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        assert graph_data.data.x.shape[1] == NODE_DIM

    def test_edge_features_shape_matches_schema(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        assert graph_data.data.edge_attr.shape[1] == EDGE_DIM

    def test_graph_matches_feature_schema(self, tracr_patchable_model):
        expected_node_dim, expected_edge_dim = get_dims()
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        assert graph_data.data.x.shape[1] == expected_node_dim
        assert graph_data.data.edge_attr.shape[1] == expected_edge_dim

    def test_edge_mappings_consistent(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Check bidirectional mapping
        for edge, idx in graph_data.edge_to_idx.items():
            assert graph_data.idx_to_edge[idx] == edge

        # Check all edges are mapped
        assert len(graph_data.edge_to_idx) == graph_data.num_edges
        assert len(graph_data.idx_to_edge) == graph_data.num_edges

    def test_node_mapping_covers_all_nodes(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # All source nodes should be mapped
        for node in graph_data.src_nodes:
            key = (node.module_name, node.head_idx)
            assert key in graph_data.node_to_idx

        # All dest nodes should be mapped
        for node in graph_data.dest_nodes:
            key = (node.module_name, node.head_idx)
            assert key in graph_data.node_to_idx

    def test_build_profiles_internal_graph_stages_when_enabled(
        self,
        tracr_patchable_model,
        monkeypatch,
        capsys,
    ):
        monkeypatch.setenv("MI_MEMORY_PROFILE", "1")
        monkeypatch.setenv("MI_GRAPH_EDGE_PROFILE_CHUNK", "16")

        builder = CircuitGraphBuilder()
        builder.build(tracr_patchable_model)

        out = capsys.readouterr().out
        assert "circuit graph sort_edges" in out
        assert "circuit graph resolve_writers" in out
        assert "circuit graph resolve_readers" in out
        assert "circuit graph index_topology" in out
        assert "circuit graph build_edge_features chunk=" in out
        assert "circuit graph edge-shape-groups" in out


class TestGroundTruthLabels:

    def test_build_with_ground_truth(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()

        # Create fake ground truth with first few edges
        edges = list(tracr_patchable_model.edges)
        ground_truth = set(edges[:5])

        graph_data = builder.build(tracr_patchable_model, ground_truth_edges=ground_truth)

        # Check labels exist
        assert graph_data.data.y is not None
        assert graph_data.data.y.shape[0] == graph_data.num_edges

        # Check labels are correct
        labels = graph_data.get_ground_truth_mask()
        assert labels.sum() == 5  # Only 5 edges are in ground truth

        for edge in ground_truth:
            idx = graph_data.edge_to_idx[edge]
            assert labels[idx] == 1.0

    def test_build_without_ground_truth(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        assert graph_data.data.y is None
        assert graph_data.get_ground_truth_mask() is None


class TestPruneScoresConversion:

    def test_edge_labels_to_prune_scores_roundtrip(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Create random edge labels
        edge_labels = torch.rand(graph_data.num_edges)

        # Convert to PruneScores
        prune_scores = edge_labels_to_prune_scores(
            tracr_patchable_model, graph_data, edge_labels
        )

        # Check structure
        assert isinstance(prune_scores, dict)
        assert len(prune_scores) > 0

        # Check that scores can be read back
        for edge, idx in graph_data.edge_to_idx.items():
            dest_module = edge.dest.module_name
            if dest_module in prune_scores:
                score = prune_scores[dest_module][edge.patch_idx].item()
                assert abs(score - edge_labels[idx].item()) < 1e-6


class TestNodeTypeDetection:

    def test_get_node_type_consistency(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Check that all nodes have valid types
        all_valid_types = set(NodeType)

        for node in graph_data.src_nodes:
            node_type = get_node_type(node)
            assert node_type in all_valid_types, f"Invalid type for {node.name}"

        for node in graph_data.dest_nodes:
            node_type = get_node_type(node)
            assert node_type in all_valid_types, f"Invalid type for {node.name}"

    def test_known_node_types_are_not_unknown(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Count how many nodes have UNKNOWN type
        unknown_count = 0
        total_src = len(graph_data.src_nodes)
        total_dest = len(graph_data.dest_nodes)

        for node in graph_data.src_nodes:
            if get_node_type(node) == NodeType.UNKNOWN:
                unknown_count += 1

        for node in graph_data.dest_nodes:
            if get_node_type(node) == NodeType.UNKNOWN:
                unknown_count += 1

        # Most nodes should be classified (allow some unknown)
        total_nodes = total_src + total_dest
        known_ratio = (total_nodes - unknown_count) / total_nodes
        assert known_ratio > 0.5, f"Too many unknown nodes: {unknown_count}/{total_nodes}"



class TestPruneScoresToEdgeLabels:

    def test_prune_scores_to_edge_labels_basic(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Create prune_scores dict with random values
        prune_scores = {}
        for mod_name, mask in tracr_patchable_model.patch_masks.items():
            prune_scores[mod_name] = torch.rand_like(mask)

        labels = prune_scores_to_edge_labels(
            graph_data, prune_scores, threshold=0.5, normalize=True
        )

        assert labels.shape[0] == graph_data.num_edges
        # Labels should be binary (0 or 1)
        assert torch.all((labels == 0) | (labels == 1))

    def test_prune_scores_to_edge_labels_threshold(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Create prune_scores with known values
        prune_scores = {}
        for mod_name, mask in tracr_patchable_model.patch_masks.items():
            # Set all to 0.6 (above 0.5 threshold)
            prune_scores[mod_name] = torch.full_like(mask, 0.6)

        labels_low = prune_scores_to_edge_labels(
            graph_data, prune_scores, threshold=0.3, normalize=False
        )
        labels_high = prune_scores_to_edge_labels(
            graph_data, prune_scores, threshold=0.7, normalize=False
        )

        # Low threshold should include more edges
        assert labels_low.sum() >= labels_high.sum()

    def test_prune_scores_to_edge_labels_no_normalize(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        prune_scores = {}
        for mod_name, mask in tracr_patchable_model.patch_masks.items():
            prune_scores[mod_name] = torch.rand_like(mask)

        labels = prune_scores_to_edge_labels(
            graph_data, prune_scores, threshold=0.5, normalize=False
        )

        assert labels.shape[0] == graph_data.num_edges

    def test_prune_scores_to_edge_labels_empty(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Empty prune_scores
        prune_scores = {}

        labels = prune_scores_to_edge_labels(
            graph_data, prune_scores, threshold=0.5, normalize=True
        )

        # All labels should be zero
        assert labels.sum() == 0

    def test_prune_scores_to_edge_labels_constant_scores(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Create prune_scores with identical values (triggers line 371-372)
        prune_scores = {}
        for mod_name, mask in tracr_patchable_model.patch_masks.items():
            prune_scores[mod_name] = torch.full_like(mask, 0.5)

        labels = prune_scores_to_edge_labels(
            graph_data, prune_scores, threshold=0.5, normalize=True
        )

        # Should not crash with division by zero
        assert labels.shape[0] == graph_data.num_edges


class TestNodeTypeSpecificCases:

    def test_mlp_input_node_type(self):
        from unittest.mock import MagicMock

        # Create a mock node that should be detected as MLP_INPUT
        mock_node = MagicMock()
        mock_node.name = "blocks.0.mlp_input"
        mock_node.module_name = "blocks.0.mlp_in"
        mock_node.head_idx = None

        node_type = get_node_type(mock_node)
        assert node_type == NodeType.MLP_INPUT

    def test_unknown_node_type(self):
        from unittest.mock import MagicMock

        # Create a mock node with unrecognizable names
        mock_node = MagicMock()
        mock_node.name = "some_random_node"
        mock_node.module_name = "totally.unknown.path"
        mock_node.head_idx = None

        node_type = get_node_type(mock_node)
        assert node_type == NodeType.UNKNOWN

    def test_format_auto_graph_node_name_keeps_mlp_input_distinct(self):
        from unittest.mock import MagicMock

        mock_node = MagicMock()
        mock_node.name = "blocks.0.mlp_input"
        mock_node.module_name = "blocks.0.hook_mlp_in"
        mock_node.head_idx = None

        assert get_node_type(mock_node) == NodeType.MLP_INPUT
        assert format_auto_graph_node_name(mock_node) == "m0.in"


class TestEdgeLabelsGradientPreservation:
    """The edge-label to prune-score conversion sits between the graph learner and the
    patched model, so a detach anywhere in it leaves the learner training on nothing
    while every loss value still looks plausible.
    """

    def test_gradient_flows_through_prune_scores(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        edge_labels = torch.rand(graph_data.num_edges, requires_grad=True)
        prune_scores = edge_labels_to_prune_scores(
            tracr_patchable_model, graph_data, edge_labels
        )

        # Sum all prune scores and backpropagate
        total = sum(ps.sum() for ps in prune_scores.values())
        total.backward()

        assert edge_labels.grad is not None
        assert edge_labels.grad.shape == edge_labels.shape
        # Each edge label should receive gradient of 1.0 (from sum)
        assert torch.allclose(edge_labels.grad, torch.ones_like(edge_labels.grad))

    def test_gradient_preserved_through_gnn_output(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Simulate GNN output (requires_grad=True like a real GNN output)
        gnn_output = torch.rand(graph_data.num_edges, requires_grad=True)
        sigmoid_output = torch.sigmoid(gnn_output)

        prune_scores = edge_labels_to_prune_scores(
            tracr_patchable_model, graph_data, sigmoid_output
        )

        # Simulate a downstream loss on prune_scores
        loss = sum((ps ** 2).sum() for ps in prune_scores.values())
        loss.backward()

        # Gradient should flow all the way back to gnn_output
        assert gnn_output.grad is not None
        assert not torch.all(gnn_output.grad == 0)


class TestEdgeLabelsToScoresErrors:

    def test_wrong_size_edge_labels(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Create edge labels with wrong size - too small
        wrong_labels = torch.rand(max(1, graph_data.num_edges - 10))  # Too few

        # Should raise IndexError when accessing out-of-bounds edge indices
        with pytest.raises(IndexError):
            edge_labels_to_prune_scores(
                tracr_patchable_model, graph_data, wrong_labels
            )

    def test_empty_edge_labels(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # Empty tensor
        empty_labels = torch.tensor([])

        # Should raise IndexError when accessing edge indices
        with pytest.raises(IndexError):
            edge_labels_to_prune_scores(
                tracr_patchable_model, graph_data, empty_labels
            )


class TestPruneScoresToEdgeLabelsErrors:

    def test_missing_module_in_prune_scores(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        # prune_scores with only some modules
        prune_scores = {}
        module_names = list(tracr_patchable_model.patch_masks.keys())
        if module_names:
            # Only include first module
            first_mod = module_names[0]
            prune_scores[first_mod] = torch.rand_like(
                tracr_patchable_model.patch_masks[first_mod]
            )

        # Should work without raising - missing modules get 0
        labels = prune_scores_to_edge_labels(
            graph_data, prune_scores, threshold=0.5, normalize=True
        )

        assert labels.shape[0] == graph_data.num_edges


class TestFeatureValues:

    def test_static_node_features_are_zero_width(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        assert graph_data.data.x.shape[1] == 0

    def test_edge_operator_features_are_finite(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        edge_features = graph_data.data.edge_attr
        assert torch.isfinite(edge_features).all()
        assert edge_features.abs().sum().item() > 0.0

    def test_node_names_include_split_readers_and_writers(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)
        node_names = set(graph_data.node_names)

        assert "input" in node_names
        assert "resid_post" in node_names
        assert any(name.endswith(".q") for name in node_names)
        assert any(name.endswith(".k") for name in node_names)
        assert any(name.endswith(".v") for name in node_names)

        mlp_names = {name for name in node_names if name.startswith("m")}
        assert not any(re.fullmatch(r"m\d+", name) for name in mlp_names)
        assert all(name.endswith((".in", ".out")) for name in mlp_names)

    def test_qkv_reader_edges_have_distinct_operator_features(self, tracr_patchable_model):
        builder = CircuitGraphBuilder()
        graph_data = builder.build(tracr_patchable_model)

        features_by_src: dict[str, dict[str, torch.Tensor]] = {}
        for edge, idx in graph_data.edge_to_idx.items():
            src_name = graph_data.node_names[int(graph_data.data.edge_index[0, idx].item())]
            dest_name = graph_data.node_names[int(graph_data.data.edge_index[1, idx].item())]
            suffix = dest_name.rsplit(".", maxsplit=1)[-1]
            if suffix in {"q", "k", "v"} and suffix not in features_by_src.setdefault(src_name, {}):
                features_by_src[src_name][suffix] = graph_data.data.edge_attr[idx]

        matched_sources = [
            src_name
            for src_name, features in features_by_src.items()
            if {"q", "k", "v"}.issubset(features)
        ]
        assert matched_sources

        for src_name in matched_sources:
            q_feature = features_by_src[src_name]["q"]
            k_feature = features_by_src[src_name]["k"]
            v_feature = features_by_src[src_name]["v"]
            if (
                q_feature.abs().sum().item() > 0.0
                and not torch.allclose(q_feature, k_feature)
                and not torch.allclose(q_feature, v_feature)
            ):
                return

        pytest.fail("Expected at least one source with distinct nonzero Q/K/V operator features")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
