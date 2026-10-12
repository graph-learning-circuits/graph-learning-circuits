from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data

import mi.graphs.component_space_features as csf
from mi.graphs.component_space_features import (
    ComponentEdgeFeatures,
    DenseComponentNodeState,
    TokenPositionSourceState,
    _align_logits_to_targets,
    _answer_diff_loss,
    _input_boundary_features,
    _prepare_batch,
    _unpack_hook_tensor,
    extract_component_features,
)
from mi.graphs.from_auto_circuit import CircuitGraphData


class TestPrepareBatch:
    def test_tensor_batch_without_pad_token_uses_all_ones_mask(self) -> None:
        model = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=None))
        clean = torch.tensor([[1, 2], [3, 4]])
        corrupt = torch.tensor([[4, 3], [2, 1]])

        clean_tokens, corrupt_tokens, attention_mask, batch_size = _prepare_batch(
            model, (clean, corrupt), torch.device("cpu")
        )

        assert batch_size == 2
        assert torch.equal(clean_tokens, clean)
        assert torch.equal(corrupt_tokens, corrupt)
        assert torch.equal(attention_mask, torch.ones_like(clean))

    def test_single_example_tensor_batch_is_unsqueezed(self) -> None:
        model = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=None))
        clean = torch.tensor([1, 2, 3, 4])
        corrupt = torch.tensor([4, 3, 2, 1])

        clean_tokens, corrupt_tokens, attention_mask, batch_size = _prepare_batch(
            model, (clean, corrupt), torch.device("cpu")
        )

        assert batch_size == 1
        assert clean_tokens.shape == (1, 4)
        assert corrupt_tokens.shape == (1, 4)
        assert attention_mask.shape == (1, 4)
        assert torch.equal(clean_tokens[0], clean)
        assert torch.equal(corrupt_tokens[0], corrupt)


class TestInputBoundaryFeatures:
    def test_input_boundary_features_preserve_exact_token_position_state(self) -> None:
        tokens = torch.tensor([[0, 1, 2, 0]])
        mask = torch.ones(1, 4, dtype=torch.long)

        features = _input_boundary_features(tokens, mask, vocab_size=3, pos_size=4)

        assert isinstance(features, TokenPositionSourceState)
        assert torch.equal(features.token_ids, tokens)
        assert torch.equal(features.attention_mask, mask)
        assert features.vocab_size == 3
        assert features.pos_size == 4


class TestAnswerDiffLoss:
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_align_logits_moves_attention_lengths_to_logits_device(self) -> None:
        logits = torch.tensor(
            [[[0.0, 1.0, 2.0], [0.0, 3.0, 4.0]]],
            dtype=torch.float32,
            device="cuda",
        )
        attention_mask = torch.tensor([[1, 1]], dtype=torch.long)
        answers = [torch.tensor([2], dtype=torch.long)]

        aligned = _align_logits_to_targets(logits, attention_mask, answers)

        assert aligned.device.type == "cuda"
        assert torch.allclose(aligned.cpu(), torch.tensor([[0.0, 3.0, 4.0]]))

    def test_prompt_batch_categorical_targets_use_kl(self) -> None:
        logits = torch.tensor(
            [
                [[0.0, 1.0, 3.0], [0.0, 4.0, 1.0]],
                [[0.0, 2.0, 1.0], [0.0, 1.0, 5.0]],
            ],
            dtype=torch.float32,
        )
        attention_mask = torch.tensor([[1, 1], [1, 1]], dtype=torch.long)
        batch = SimpleNamespace(
            answers=torch.tensor([[[2]], [[2]]], dtype=torch.long),
            wrong_answers=torch.tensor([[[1]], [[1]]], dtype=torch.long),
        )

        result = _answer_diff_loss(logits, attention_mask, batch)
        aligned_logits = _align_logits_to_targets(logits, attention_mask, batch.answers)

        expected = torch.nn.functional.kl_div(
            torch.nn.functional.log_softmax(aligned_logits, dim=-1),
            torch.nn.functional.one_hot(
                batch.answers.squeeze(dim=-1), num_classes=3
            ).float(),
            reduction="batchmean",
            log_target=False,
        )
        assert torch.isclose(result, expected)

    def test_prompt_batch_categorical_targets_ignore_direct_program_padding(
        self,
    ) -> None:
        logits = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.0, 1.0, 3.0], [2.0, 1.0, 0.0]]],
            dtype=torch.float32,
        )
        changed_padding_logits = logits.clone()
        changed_padding_logits[0, 2] = torch.tensor([100.0, -100.0, 50.0])
        attention_mask = torch.ones(1, 3, dtype=torch.long)
        batch = SimpleNamespace(
            answers=torch.tensor([[[2], [-100]]], dtype=torch.long),
            wrong_answers=torch.tensor([[[1], [-100]]], dtype=torch.long),
        )

        result = _answer_diff_loss(logits, attention_mask, batch)
        changed_result = _answer_diff_loss(
            changed_padding_logits,
            attention_mask,
            batch,
        )
        expected = -torch.nn.functional.log_softmax(logits[0, 1], dim=-1)[2]

        assert torch.isclose(result, expected)
        assert torch.isclose(changed_result, expected)

    def test_prompt_batch_regression_targets_use_l1(self) -> None:
        logits = torch.tensor(
            [
                [[0.0, 1.0], [2.0, 3.0]],
                [[1.0, 2.0], [3.0, 4.0]],
            ],
            dtype=torch.float32,
        )
        attention_mask = torch.tensor([[1, 1], [1, 1]], dtype=torch.long)
        batch = SimpleNamespace(
            answers=torch.tensor(
                [
                    [[0.5, 1.5]],
                    [[2.5, 3.5]],
                ],
                dtype=torch.float32,
            ),
            wrong_answers=torch.zeros(2, 1, 2, dtype=torch.float32),
        )

        result = _answer_diff_loss(logits, attention_mask, batch)
        aligned_logits = _align_logits_to_targets(logits, attention_mask, batch.answers)

        expected = torch.nn.functional.l1_loss(aligned_logits, batch.answers)
        assert torch.isclose(result, expected)

    def test_tuple_batch_uses_label_branch(self, monkeypatch) -> None:
        logits = torch.randn(2, 3, 5)
        attention_mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
        labels = torch.tensor([[1, 0], [2, 1]])
        seen: dict[str, Tensor | bool] = {}

        def fake_logit_diff(
            clean_logits: Tensor,
            corrupt_logits: Tensor,
            input_lengths: Tensor,
            actual_labels: Tensor,
            loss: bool,
        ) -> Tensor:
            seen["clean_logits"] = clean_logits
            seen["corrupt_logits"] = corrupt_logits
            seen["input_lengths"] = input_lengths
            seen["labels"] = actual_labels
            seen["loss"] = loss
            return torch.tensor(7.0)

        monkeypatch.setattr(csf, "logit_diff", fake_logit_diff)

        result = _answer_diff_loss(logits, attention_mask, (None, None, labels))

        assert result.item() == 7.0
        assert torch.equal(seen["clean_logits"], logits)
        assert torch.equal(seen["corrupt_logits"], logits)
        assert torch.equal(seen["input_lengths"], torch.tensor([3, 2]))
        assert torch.equal(seen["labels"], labels)
        assert seen["loss"] is True


class TestUnpackHookTensor:
    def test_unpack_hook_tensor_preserves_positions_and_selects_head(self) -> None:
        tensor = torch.tensor(
            [[[[1.0, 1.0], [5.0, 5.0]]], [[[2.0, 2.0], [6.0, 6.0]]]]
        ).repeat(1, 3, 1, 1)
        out = [None]

        _unpack_hook_tensor(tensor, node_idx=0, out=out, head_idx=1)

        assert isinstance(out[0], DenseComponentNodeState)
        assert torch.allclose(
            out[0].values,
            torch.tensor(
                [
                    [[5.0, 5.0], [5.0, 5.0], [5.0, 5.0]],
                    [[6.0, 6.0], [6.0, 6.0], [6.0, 6.0]],
                ]
            ),
        )
        assert out[0].values.device.type == "cpu"

    def test_unpack_hook_tensor_preserves_all_positions(self) -> None:
        tensor = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32)
        out = [None]

        _unpack_hook_tensor(
            tensor,
            node_idx=0,
            out=out,
        )

        assert isinstance(out[0], DenseComponentNodeState)
        assert torch.allclose(out[0].values, tensor)


class _HooksCtx:
    def __init__(
        self,
        fwd_tensors_clean: dict[str, Tensor],
        fwd_tensors_corrupt: dict[str, Tensor],
        grad_tensors: dict[str, Tensor],
    ):
        self._fwd_clean = fwd_tensors_clean
        self._fwd_corrupt = fwd_tensors_corrupt
        self._grad_map = grad_tensors
        self._captured_fwd: list = []
        self._captured_bwd: list = []
        self._fwd_calls = 0

    @contextlib.contextmanager
    def __call__(self, fwd_hooks=None, bwd_hooks=None, **kwargs):
        del kwargs
        self._captured_fwd = fwd_hooks or []
        self._captured_bwd = bwd_hooks or []
        yield
        self._captured_fwd = []
        self._captured_bwd = []

    def fire_fwd(self) -> None:
        tensors = self._fwd_clean if self._fwd_calls % 2 == 0 else self._fwd_corrupt
        self._fwd_calls += 1
        for name, fn in self._captured_fwd:
            if name in tensors:
                fn(tensors[name], None)

    def fire_bwd(self) -> None:
        for name, fn in self._captured_bwd:
            if name in self._grad_map:
                fn(self._grad_map[name], None)


class _MockPatchModel:
    def __init__(
        self,
        *,
        d_vocab: int,
        clean_cache: dict[str, Tensor],
        corrupt_cache: dict[str, Tensor],
        bwd_grads: dict[str, Tensor],
    ):
        self._hooks_ctx = _HooksCtx(clean_cache, corrupt_cache, bwd_grads)
        hooks_ctx = self._hooks_ctx

        class _WrappedModel:
            cfg = SimpleNamespace(d_vocab=d_vocab)
            tokenizer = SimpleNamespace(pad_token_id=None)

            def parameters(self):
                yield torch.zeros(1)

            @property
            def hooks(self):
                return hooks_ctx

        self.wrapped_model = _WrappedModel()

    def zero_grad(self, set_to_none=False):
        del set_to_none

    def __call__(self, tokens: Tensor, attention_mask=None) -> Tensor:
        del attention_mask
        self._hooks_ctx.fire_fwd()
        hooks_ctx = self._hooks_ctx

        class _FireOnBackward(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                del ctx
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                del ctx
                hooks_ctx.fire_bwd()
                return grad

        batch, seq = tokens.shape
        x = torch.zeros(batch, seq, self.wrapped_model.cfg.d_vocab, requires_grad=True)
        return _FireOnBackward.apply(x)


@pytest.fixture
def batch_factory():
    def make(batch_size: int = 2, seq_len: int = 3):
        clean = torch.tensor([[0, 1, 1], [2, 2, 0]], dtype=torch.long)[
            :batch_size, :seq_len
        ]
        corrupt = torch.tensor([[1, 1, 1], [0, 0, 2]], dtype=torch.long)[
            :batch_size, :seq_len
        ]
        labels = torch.tensor([[1, 0], [2, 1]], dtype=torch.long)[:batch_size]
        return clean, corrupt, labels

    return make


def _graph_data_with_attn_and_boundaries() -> CircuitGraphData:
    embed_src = SimpleNamespace(
        module_name="blocks.0.hook_resid_pre",
        head_idx=None,
        weight="embed.W_E",
    )
    attn_src = SimpleNamespace(
        module_name="blocks.0.attn.hook_result",
        head_idx=0,
        weight="blocks.0.attn.W_O",
    )
    attn_dest = SimpleNamespace(
        module_name="blocks.0.hook_q_input",
        head_idx=0,
        weight="blocks.0.attn.W_Q",
    )
    unembed_dest = SimpleNamespace(
        module_name="blocks.0.hook_resid_post",
        head_idx=None,
        weight="unembed.W_U",
    )
    node_to_idx = {
        (embed_src.module_name, embed_src.head_idx): 0,
        (attn_src.module_name, attn_src.head_idx): 1,
        (attn_dest.module_name, attn_dest.head_idx): 2,
        (unembed_dest.module_name, unembed_dest.head_idx): 3,
    }
    data = Data(
        edge_index=torch.tensor([[0, 1], [2, 3]], dtype=torch.long), num_nodes=4
    )
    return CircuitGraphData(
        data=data,
        node_to_idx=node_to_idx,
        edge_to_idx={},
        idx_to_edge={},
        src_nodes=[embed_src, attn_src],
        dest_nodes=[attn_dest, unembed_dest],
        nodes=[embed_src, attn_src, attn_dest, unembed_dest],
    )


class TestExtractComponentFeatures:
    def test_input_boundary_write_matrix_resolution_errors_fail_closed(
        self,
        monkeypatch,
        batch_factory,
    ) -> None:
        def fail_resolution(patch_model, node):
            del patch_model, node
            raise RuntimeError("write matrix resolution failed")

        monkeypatch.setattr(csf, "resolve_auto_write_matrix", fail_resolution)
        model = _MockPatchModel(
            d_vocab=4,
            clean_cache={},
            corrupt_cache={},
            bwd_grads={},
        )

        with pytest.raises(RuntimeError, match="write matrix resolution failed"):
            extract_component_features(
                model,
                _graph_data_with_attn_and_boundaries(),
                batch_factory(),
            )

    def test_extract_component_features_populates_attention_and_boundary_slots(
        self,
        monkeypatch,
        batch_factory,
    ) -> None:
        monkeypatch.setattr(
            csf, "_answer_diff_loss", lambda logits, attention_mask, batch: logits.sum()
        )
        monkeypatch.setattr(
            csf, "resolve_auto_write_matrix", lambda patch_model, node: torch.eye(4)
        )

        clean_z = torch.full((2, 3, 1, 2), 3.0)
        corrupt_z = torch.full((2, 3, 1, 2), 7.0)
        clean_q = torch.full((2, 3, 1, 2), 13.0)
        corrupt_q = torch.full((2, 3, 1, 2), 17.0)
        z_grad = torch.full((2, 3, 1, 2), 19.0)
        q_grad = torch.full((2, 3, 1, 2), 5.0)
        input_grad = torch.full((2, 3, 4), 23.0)

        model = _MockPatchModel(
            d_vocab=4,
            clean_cache={
                "blocks.0.attn.hook_z": clean_z,
                "blocks.0.attn.hook_q": clean_q,
            },
            corrupt_cache={
                "blocks.0.attn.hook_z": corrupt_z,
                "blocks.0.attn.hook_q": corrupt_q,
            },
            bwd_grads={
                "blocks.0.hook_resid_pre": input_grad,
                "blocks.0.attn.hook_z": z_grad,
                "blocks.0.attn.hook_q": q_grad,
            },
        )
        graph_data = _graph_data_with_attn_and_boundaries()

        result = extract_component_features(model, graph_data, batch_factory())

        assert isinstance(result, ComponentEdgeFeatures)
        assert isinstance(result.clean_by_node[0], TokenPositionSourceState)
        assert isinstance(result.corrupt_by_node[0], TokenPositionSourceState)
        assert torch.equal(
            result.clean_by_node[0].token_ids,
            torch.tensor([[0, 1, 1], [2, 2, 0]], dtype=torch.long),
        )
        assert torch.equal(
            result.corrupt_by_node[0].token_ids,
            torch.tensor([[1, 1, 1], [0, 0, 2]], dtype=torch.long),
        )
        assert torch.equal(result.position_mask, torch.ones(2, 3, dtype=torch.bool))
        assert isinstance(result.clean_by_node[1], DenseComponentNodeState)
        assert isinstance(result.corrupt_by_node[1], DenseComponentNodeState)
        assert isinstance(result.grad_by_node[0], DenseComponentNodeState)
        assert isinstance(result.grad_by_node[1], DenseComponentNodeState)
        assert isinstance(result.clean_by_node[2], DenseComponentNodeState)
        assert isinstance(result.corrupt_by_node[2], DenseComponentNodeState)
        assert isinstance(result.grad_by_node[2], DenseComponentNodeState)
        assert isinstance(result.clean_by_node[3], DenseComponentNodeState)
        assert isinstance(result.corrupt_by_node[3], DenseComponentNodeState)
        assert isinstance(result.grad_by_node[3], DenseComponentNodeState)
        assert torch.allclose(
            result.grad_by_node[0].values, torch.full((2, 3, 4), 23.0)
        )
        assert torch.allclose(
            result.clean_by_node[1].values, torch.full((2, 3, 2), 3.0)
        )
        assert torch.allclose(
            result.corrupt_by_node[1].values, torch.full((2, 3, 2), 7.0)
        )
        assert torch.allclose(
            result.grad_by_node[1].values, torch.full((2, 3, 2), 19.0)
        )
        assert torch.allclose(
            result.clean_by_node[2].values, torch.full((2, 3, 2), 13.0)
        )
        assert torch.allclose(
            result.corrupt_by_node[2].values, torch.full((2, 3, 2), 17.0)
        )
        assert torch.allclose(result.grad_by_node[2].values, torch.full((2, 3, 2), 5.0))
        assert torch.allclose(result.clean_by_node[3].values, torch.zeros(2, 3, 4))
        assert torch.allclose(result.corrupt_by_node[3].values, torch.zeros(2, 3, 4))
        assert torch.allclose(result.grad_by_node[3].values, torch.ones(2, 3, 4))
