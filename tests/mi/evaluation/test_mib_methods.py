import pytest
import torch
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

pytestmark = pytest.mark.compatibility


class _MockNode:
    def __init__(self, name: str):
        self.name = name


class _MockEdge:
    def __init__(self, src_name: str, dest_name: str):
        self.src = _MockNode(src_name)
        self.dest = _MockNode(dest_name)


class TestAutocircuitEdgeToMibName:

    def test_input_to_qkv(self):
        from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name
        edge = _MockEdge("Resid Start", "A0.1.Q")
        assert autocircuit_edge_to_mib_name(edge) == "input->a0.h1<q>"

    def test_attn_to_mlp(self):
        from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name
        edge = _MockEdge("A0.0", "MLP 1")
        assert autocircuit_edge_to_mib_name(edge) == "a0.h0->m1"

    def test_mlp_to_logits(self):
        from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name
        edge = _MockEdge("MLP 0", "Resid End")
        assert autocircuit_edge_to_mib_name(edge) == "m0->logits"

    def test_attn_to_attn_with_qkv(self):
        from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name
        edge = _MockEdge("A0.0", "A1.0.K")
        assert autocircuit_edge_to_mib_name(edge) == "a0.h0->a1.h0<k>"

    def test_input_to_mlp(self):
        from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name
        edge = _MockEdge("Resid Start", "MLP 0")
        assert autocircuit_edge_to_mib_name(edge) == "input->m0"

    def test_attn_to_logits(self):
        from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name
        edge = _MockEdge("A5.3", "Resid End")
        assert autocircuit_edge_to_mib_name(edge) == "a5.h3->logits"


class TestAutocircuitToEapNodeName:

    def test_resid_start(self):
        from mi.evaluation.mib_methods import autocircuit_to_eap_node_name
        assert autocircuit_to_eap_node_name("Resid Start") == ("input", None)

    def test_resid_end(self):
        from mi.evaluation.mib_methods import autocircuit_to_eap_node_name
        assert autocircuit_to_eap_node_name("Resid End") == ("logits", None)

    def test_attention_head(self):
        from mi.evaluation.mib_methods import autocircuit_to_eap_node_name
        assert autocircuit_to_eap_node_name("A0.1") == ("a0.h1", None)
        assert autocircuit_to_eap_node_name("A2.5") == ("a2.h5", None)

    def test_attention_head_qkv(self):
        from mi.evaluation.mib_methods import autocircuit_to_eap_node_name
        assert autocircuit_to_eap_node_name("A0.1.Q") == ("a0.h1", "q")
        assert autocircuit_to_eap_node_name("A2.5.K") == ("a2.h5", "k")
        assert autocircuit_to_eap_node_name("A3.0.V") == ("a3.h0", "v")

    def test_mlp(self):
        from mi.evaluation.mib_methods import autocircuit_to_eap_node_name
        assert autocircuit_to_eap_node_name("MLP 0") == ("m0", None)
        assert autocircuit_to_eap_node_name("MLP 5") == ("m5", None)

    def test_resid_post(self):
        from mi.evaluation.mib_methods import autocircuit_to_eap_node_name
        assert autocircuit_to_eap_node_name("Resid Post 0") == (None, None)
        assert autocircuit_to_eap_node_name("Resid Post 3") == (None, None)

    def test_cached_attention_head_names(self):
        from mi.evaluation.mib_methods import autocircuit_to_eap_node_name
        assert autocircuit_to_eap_node_name("a0.h1") == ("a0.h1", None)
        assert autocircuit_to_eap_node_name("a2.h5.q") == ("a2.h5", "q")
        assert autocircuit_to_eap_node_name("a3.h0.k") == ("a3.h0", "k")
        assert autocircuit_to_eap_node_name("a4.h2.v") == ("a4.h2", "v")

    def test_cached_mlp_and_output_names(self):
        from mi.evaluation.mib_methods import autocircuit_to_eap_node_name
        assert autocircuit_to_eap_node_name("input") == ("input", None)
        assert autocircuit_to_eap_node_name("m0.in") == ("m0", None)
        assert autocircuit_to_eap_node_name("m5.out") == ("m5", None)
        assert autocircuit_to_eap_node_name("resid_post") == ("logits", None)
        assert autocircuit_to_eap_node_name("logits") == ("logits", None)

    def test_unknown(self):
        from mi.evaluation.mib_methods import autocircuit_to_eap_node_name
        assert autocircuit_to_eap_node_name("Unknown Node") == (None, None)

    def test_cached_edge_names_round_trip(self):
        from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name
        assert autocircuit_edge_to_mib_name(_MockEdge("input", "a0.h1.q")) == "input->a0.h1<q>"
        assert autocircuit_edge_to_mib_name(_MockEdge("a0.h0", "m1.in")) == "a0.h0->m1"
        assert autocircuit_edge_to_mib_name(_MockEdge("m0.out", "resid_post")) == "m0->logits"


class TestEapScoresToFlatEdges:

    def test_basic_conversion(self):
        from mi.evaluation.mib_methods import eap_scores_to_flat_edges

        # Create mock edge score matrix [n_forward, n_backward]
        # EAP nodes: input (0), a0.h0 (1), m0 (2)
        eap_scores_matrix = torch.tensor([
            [0.5, 0.3],  # input -> [a0.h0, m0]
            [0.8, 0.2],  # a0.h0 -> [a0.h0, m0]
            [0.1, 0.9],  # m0 -> [a0.h0, m0]
        ])

        # Create mock Edge objects with auto-circuit naming
        class MockNode:
            def __init__(self, name):
                self.name = name

        class MockEdge:
            def __init__(self, src_name, dest_name):
                self.src = MockNode(src_name)
                self.dest = MockNode(dest_name)

        # Create edges with auto-circuit names that map to EAP names:
        # "Resid Start" -> "input" (forward_idx=0)
        # "A0.0" -> "a0.h0" (forward_idx=1, backward_idx=0)
        # "MLP 0" -> "m0" (forward_idx=2, backward_idx=1)
        edges = [
            MockEdge("Resid Start", "A0.0"),  # input -> a0.h0: matrix[0,0]=0.5
            MockEdge("Resid Start", "MLP 0"),  # input -> m0: matrix[0,1]=0.3
            MockEdge("A0.0", "A0.0"),  # a0.h0 -> a0.h0: matrix[1,0]=0.8
            MockEdge("MLP 0", "MLP 0"),  # m0 -> m0: matrix[2,1]=0.9
        ]

        graph_data = MagicMock()
        graph_data.num_edges = 4
        graph_data.edge_to_idx = {e: i for i, e in enumerate(edges)}

        # Create mock eap_graph with EAP node names
        class MockEapNode:
            def __init__(self, name):
                self._name = name

        eap_nodes = {
            "input": MockEapNode("input"),
            "a0.h0": MockEapNode("a0.h0"),
            "m0": MockEapNode("m0"),
        }

        eap_graph = MagicMock()
        eap_graph.nodes = eap_nodes

        # Map EAP node objects to their indices
        def mock_forward_index(node):
            if node._name == "input":
                return 0
            elif node._name == "a0.h0":
                return 1
            elif node._name == "m0":
                return 2
            return 0

        def mock_backward_index(node, qkv=None):
            # Non-attention nodes carry no qkv role
            if node._name == "a0.h0":
                return 0
            elif node._name == "m0":
                return 1
            return 0

        eap_graph.forward_index = mock_forward_index
        eap_graph.backward_index = mock_backward_index

        result = eap_scores_to_flat_edges(eap_scores_matrix, graph_data, eap_graph)

        assert result.shape[0] == 4
        # Check that signed values are preserved with proper name mapping
        assert result[0] == eap_scores_matrix[0, 0]  # Resid Start -> A0.0: 0.5
        assert result[1] == eap_scores_matrix[0, 1]  # Resid Start -> MLP 0: 0.3
        assert result[2] == eap_scores_matrix[1, 0]  # A0.0 -> A0.0: 0.8
        assert result[3] == eap_scores_matrix[2, 1]  # MLP 0 -> MLP 0: 0.9

    def test_unmapped_nodes_return_zero(self):
        from mi.evaluation.mib_methods import eap_scores_to_flat_edges

        eap_scores_matrix = torch.tensor([[1.0]])

        class MockNode:
            def __init__(self, name):
                self.name = name

        class MockEdge:
            def __init__(self, src_name, dest_name):
                self.src = MockNode(src_name)
                self.dest = MockNode(dest_name)

        # Edge with Resid Post (unmapped) should get zero
        edges = [MockEdge("Resid Post 0", "MLP 0")]

        graph_data = MagicMock()
        graph_data.num_edges = 1
        graph_data.edge_to_idx = {e: i for i, e in enumerate(edges)}

        eap_graph = MagicMock()
        eap_graph.nodes = {"m0": MagicMock()}

        result = eap_scores_to_flat_edges(eap_scores_matrix, graph_data, eap_graph)

        assert result[0] == 0.0  # Unmapped source -> zero score

    def test_qkv_nodes_map_correctly(self):
        from mi.evaluation.mib_methods import eap_scores_to_flat_edges

        # 2x3 matrix: [input, a0.h0] x [a0.h0.q, a0.h0.k, a0.h0.v]
        eap_scores_matrix = torch.tensor([
            [0.1, 0.2, 0.3],  # input -> q, k, v
            [0.4, 0.5, 0.6],  # a0.h0 -> q, k, v
        ])

        class MockNode:
            def __init__(self, name):
                self.name = name

        class MockEdge:
            def __init__(self, src_name, dest_name):
                self.src = MockNode(src_name)
                self.dest = MockNode(dest_name)

        # Create edges with QKV destinations
        edges = [
            MockEdge("Resid Start", "A0.0.Q"),  # input -> a0.h0.q: [0,0]=0.1
            MockEdge("Resid Start", "A0.0.K"),  # input -> a0.h0.k: [0,1]=0.2
            MockEdge("Resid Start", "A0.0.V"),  # input -> a0.h0.v: [0,2]=0.3
        ]

        graph_data = MagicMock()
        graph_data.num_edges = 3
        graph_data.edge_to_idx = {e: i for i, e in enumerate(edges)}

        # Create mock eap_graph with nodes and backward_index that handles qkv
        class MockEapNode:
            def __init__(self, name):
                self._name = name

        eap_nodes = {
            "input": MockEapNode("input"),
            "a0.h0": MockEapNode("a0.h0"),
        }

        eap_graph = MagicMock()
        eap_graph.nodes = eap_nodes

        def mock_forward_index(node):
            return 0 if node._name == "input" else 1

        def mock_backward_index(node, qkv=None):
            # backward_index depends on qkv for attention nodes
            if qkv == "q":
                return 0
            elif qkv == "k":
                return 1
            elif qkv == "v":
                return 2
            return 0

        eap_graph.forward_index = mock_forward_index
        eap_graph.backward_index = mock_backward_index

        result = eap_scores_to_flat_edges(eap_scores_matrix, graph_data, eap_graph)

        assert result.shape[0] == 3
        assert result[0] == 0.1  # input -> A0.0.Q
        assert result[1] == 0.2  # input -> A0.0.K
        assert result[2] == 0.3  # input -> A0.0.V

    def test_negative_scores_preserved(self):
        """EAP scores are signed, and the sign carries the direction of the effect.
        Taking absolute values here would reorder the edges without failing anything.
        """
        from mi.evaluation.mib_methods import eap_scores_to_flat_edges

        # Matrix with negative scores
        eap_scores_matrix = torch.tensor([
            [-0.5, 0.3],   # input -> [a0.h0, m0]
            [0.8, -0.2],   # a0.h0 -> [a0.h0, m0]
        ])

        class MockNode:
            def __init__(self, name):
                self.name = name

        class MockEdge:
            def __init__(self, src_name, dest_name):
                self.src = MockNode(src_name)
                self.dest = MockNode(dest_name)

        edges = [
            MockEdge("Resid Start", "A0.0"),  # input -> a0.h0: matrix[0,0]=-0.5
            MockEdge("Resid Start", "MLP 0"),  # input -> m0: matrix[0,1]=0.3
            MockEdge("A0.0", "A0.0"),          # a0.h0 -> a0.h0: matrix[1,0]=0.8
            MockEdge("A0.0", "MLP 0"),         # a0.h0 -> m0: matrix[1,1]=-0.2
        ]

        graph_data = MagicMock()
        graph_data.num_edges = 4
        graph_data.edge_to_idx = {e: i for i, e in enumerate(edges)}

        class MockEapNode:
            def __init__(self, name):
                self._name = name

        eap_nodes = {
            "input": MockEapNode("input"),
            "a0.h0": MockEapNode("a0.h0"),
            "m0": MockEapNode("m0"),
        }

        eap_graph = MagicMock()
        eap_graph.nodes = eap_nodes

        def mock_forward_index(node):
            return {"input": 0, "a0.h0": 1, "m0": 2}[node._name]

        def mock_backward_index(node, qkv=None):
            return {"a0.h0": 0, "m0": 1}[node._name]

        eap_graph.forward_index = mock_forward_index
        eap_graph.backward_index = mock_backward_index

        result = eap_scores_to_flat_edges(eap_scores_matrix, graph_data, eap_graph)

        assert result.shape[0] == 4
        assert result[0].item() == pytest.approx(-0.5)  # negative preserved
        assert result[1].item() == pytest.approx(0.3)
        assert result[2].item() == pytest.approx(0.8)
        assert result[3].item() == pytest.approx(-0.2)  # negative preserved


class TestPopulateEapGraphScores:

    def test_negative_scores_preserved(self):
        from mi.evaluation.mib_methods import populate_eap_graph_scores

        # Matrix with negative scores
        eap_scores_matrix = torch.tensor([
            [-0.7, 0.4],   # input -> [a0.h0, m0]
            [0.6, -0.3],   # a0.h0 -> [a0.h0, m0]
        ])

        class MockNode:
            def __init__(self, name):
                self.name = name

        class MockEdge:
            def __init__(self, src_name, dest_name):
                self.src = MockNode(src_name)
                self.dest = MockNode(dest_name)

        edges = [
            MockEdge("Resid Start", "A0.0"),  # input -> a0.h0
            MockEdge("Resid Start", "MLP 0"),  # input -> m0
        ]

        graph_data = MagicMock()
        graph_data.edge_to_idx = {e: i for i, e in enumerate(edges)}

        class MockEapNode:
            def __init__(self, name):
                self._name = name

        eap_nodes = {
            "input": MockEapNode("input"),
            "a0.h0": MockEapNode("a0.h0"),
            "m0": MockEapNode("m0"),
        }

        mock_edge_input_a0 = MagicMock()
        mock_edge_input_m0 = MagicMock()

        eap_graph = MagicMock()
        eap_graph.nodes = eap_nodes
        eap_graph.edges = {
            "input->a0.h0": mock_edge_input_a0,
            "input->m0": mock_edge_input_m0,
        }

        def mock_forward_index(node):
            return {"input": 0, "a0.h0": 1}[node._name]

        def mock_backward_index(node, qkv=None):
            return {"a0.h0": 0, "m0": 1}[node._name]

        eap_graph.forward_index = mock_forward_index
        eap_graph.backward_index = mock_backward_index

        populate_eap_graph_scores(eap_graph, eap_scores_matrix, graph_data)

        # Negative score must be preserved, not abs'd
        assert mock_edge_input_a0.score == pytest.approx(-0.7)
        assert mock_edge_input_m0.score == pytest.approx(0.4)


class TestAutocircuitWarmstartLogits:

    def test_preserves_graph_edge_order_and_default_fill(self):
        from mi.evaluation.mib_methods import eap_scores_to_autocircuit_warmstart_logits

        edges = [
            _MockEdge("Resid Start", "A0.0"),
            _MockEdge("A0.0", "MLP 1"),
            _MockEdge("MLP 1", "Resid End"),
        ]
        graph_data = MagicMock()
        graph_data.num_edges = 3
        graph_data.edge_to_idx = {edge: idx for idx, edge in enumerate(edges)}

        with patch(
            "mi.evaluation.mib_methods._eap_scores_to_raw_attr_score_dict",
            return_value={"dummy": {"score": 1.0}},
        ), patch(
            "mi.evaluation.mib_methods._mib_style_log_alpha_map",
            return_value={("k0", "r0"): 1.5, ("k1", "r1"): -2.0},
        ), patch(
            "mi.evaluation.mib_methods._mib_edge_name_to_key",
            side_effect=[("k0", "r0"), ("k1", "r1"), ("missing", "missing")],
        ), patch(
            "mi.importance.training.loss_utils.compute_init_log_alpha",
            return_value=-9.0,
        ):
            logits = eap_scores_to_autocircuit_warmstart_logits(
                torch.tensor([[0.0]]),
                graph_data,
                MagicMock(),
            )

        assert torch.equal(logits, torch.tensor([1.5, -2.0, -9.0]))


class TestRunEapMethod:

    def test_rejects_retired_activation_ig(self):
        from mi.evaluation.mib_methods import run_eap_method

        with pytest.raises(ValueError, match="Unsupported attribution method"):
            run_eap_method(
                model=MagicMock(),
                eap_graph=MagicMock(),
                dataloader=[],
                method="EAP-IG-activations",
            )


class TestPatchedEapRuntime:

    def test_patches_and_restores_evaluate_module_symbols(self):
        import eap.evaluate as eval_module
        import eap.utils as utils_module
        from mi.evaluation.mib_methods import patched_eap_runtime

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.zeros(1))
                self.tokenizer = MagicMock()
                self.cfg = SimpleNamespace(
                    use_normalization_before_and_after=False,
                    device=self.param.device,
                    dtype=torch.float32,
                )

        model = DummyModel()
        original_eval_tokenize_plus = eval_module.tokenize_plus
        original_eval_make_hooks = eval_module.make_hooks_and_matrices
        original_eval_evaluate_graph = eval_module.evaluate_graph
        original_utils_tokenize_plus = utils_module.tokenize_plus
        original_utils_make_hooks = utils_module.make_hooks_and_matrices

        with patched_eap_runtime(model):
            assert eval_module.tokenize_plus is not original_eval_tokenize_plus
            assert eval_module.make_hooks_and_matrices is not original_eval_make_hooks
            assert eval_module.evaluate_graph is not original_eval_evaluate_graph
            assert utils_module.tokenize_plus is not original_utils_tokenize_plus
            assert utils_module.make_hooks_and_matrices is not original_utils_make_hooks

        assert eval_module.tokenize_plus is original_eval_tokenize_plus
        assert eval_module.make_hooks_and_matrices is original_eval_make_hooks
        assert eval_module.evaluate_graph is original_eval_evaluate_graph
        assert utils_module.tokenize_plus is original_utils_tokenize_plus
        assert utils_module.make_hooks_and_matrices is original_utils_make_hooks


class TestAlignTensorLike:

    def test_aligns_dtype_to_reference(self):
        from mi.evaluation.mib_methods import _align_tensor_like

        update = torch.ones(2, dtype=torch.float64)
        reference = torch.zeros(2, dtype=torch.float32)

        aligned = _align_tensor_like(update, reference)

        assert aligned.dtype == torch.float32
        assert aligned.device == reference.device
        assert torch.equal(aligned, torch.ones(2, dtype=torch.float32))

    def test_moves_to_reference_device_contract(self):
        from mi.evaluation.mib_methods import _align_tensor_like

        value = MagicMock()
        value.device = torch.device("cpu")
        value.dtype = torch.float32
        moved = object()
        value.to.return_value = moved
        reference = SimpleNamespace(device=torch.device("cuda:2"), dtype=torch.float16)

        aligned = _align_tensor_like(value, reference)

        value.to.assert_called_once_with(device=reference.device, dtype=reference.dtype)
        assert aligned is moved

    def test_is_noop_when_device_and_dtype_already_match(self):
        from mi.evaluation.mib_methods import _align_tensor_like

        value = MagicMock()
        value.device = torch.device("cpu")
        value.dtype = torch.float32
        reference = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)

        aligned = _align_tensor_like(value, reference)

        value.to.assert_not_called()
        assert aligned is value


class TestWrapDataloaderAsTuples:

    def test_converts_prompt_pair_batch_to_tuple(self):
        from mi.evaluation.mib_methods import wrap_dataloader_as_tuples

        batch = MagicMock()
        batch.clean = torch.tensor([[1, 2, 3]])
        batch.corrupt = torch.tensor([[4, 5, 6]])
        batch.answers = torch.tensor([[7]])

        results = list(wrap_dataloader_as_tuples([batch]))
        assert len(results) == 1
        clean, corrupt, answers = results[0]
        assert torch.equal(clean, batch.clean)
        assert torch.equal(corrupt, batch.corrupt)
        assert torch.equal(answers, batch.answers)

    def test_passes_through_plain_tuples(self):
        from mi.evaluation.mib_methods import wrap_dataloader_as_tuples

        clean = torch.tensor([[1, 2]])
        corrupt = torch.tensor([[3, 4]])
        label = torch.tensor([0])
        data = [(clean, corrupt, label)]

        results = list(wrap_dataloader_as_tuples(data))
        assert len(results) == 1
        out = results[0]
        assert isinstance(out, tuple)
        assert torch.equal(out[0], clean)
        assert torch.equal(out[1], corrupt)
        assert torch.equal(out[2], label)

    def test_multiple_batches(self):
        from mi.evaluation.mib_methods import wrap_dataloader_as_tuples

        batches = []
        for i in range(3):
            b = MagicMock()
            b.clean = torch.tensor([[i]])
            b.corrupt = torch.tensor([[i + 10]])
            b.answers = torch.tensor([[i + 20]])
            batches.append(b)

        results = list(wrap_dataloader_as_tuples(batches))
        assert len(results) == 3
        for i, (clean, corrupt, answers) in enumerate(results):
            assert clean.item() == i
            assert corrupt.item() == i + 10
            assert answers.item() == i + 20

    def test_yields_correct_format_for_eap_unpacking(self):
        from mi.evaluation.mib_methods import wrap_dataloader_as_tuples

        batch = MagicMock()
        batch.clean = torch.randn(4, 10)
        batch.corrupt = torch.randn(4, 10)
        batch.answers = torch.tensor([1, 2, 3, 4])

        for clean, corrupted, label in wrap_dataloader_as_tuples([batch]):
            assert clean.shape == (4, 10)
            assert corrupted.shape == (4, 10)
            assert label.shape == (4,)

    def test_combines_correct_and_wrong_answers_when_available(self):
        """MIB expects labels as [correct, wrong] in that order.
        Emitting only the correct answer changes what the metric measures.
        """
        from mi.evaluation.mib_methods import wrap_dataloader_as_tuples

        batch = MagicMock()
        batch.clean = torch.tensor([[1, 2, 3], [4, 5, 6]])
        batch.corrupt = torch.tensor([[7, 8, 9], [10, 11, 12]])
        batch.answers = torch.tensor([[13], [14]])
        batch.wrong_answers = torch.tensor([[15], [16]])

        [(clean, corrupt, label)] = list(wrap_dataloader_as_tuples([batch]))
        assert torch.equal(clean, batch.clean)
        assert torch.equal(corrupt, batch.corrupt)
        assert torch.equal(label, torch.tensor([[13, 15], [14, 16]]))
