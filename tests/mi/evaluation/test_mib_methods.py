from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

pytestmark = pytest.mark.compatibility


@pytest.mark.parametrize(
    "source,target,expected",
    [
        ("Resid Start", "A0.1.Q", "input->a0.h1<q>"),
        ("A0.0", "MLP 1", "a0.h0->m1"),
        ("MLP 0", "Resid End", "m0->logits"),
        ("A0.0", "A1.0.K", "a0.h0->a1.h0<k>"),
        ("Resid Start", "MLP 0", "input->m0"),
        ("A5.3", "Resid End", "a5.h3->logits"),
        ("input", "a0.h1.q", "input->a0.h1<q>"),
        ("a0.h0", "m1.in", "a0.h0->m1"),
        ("m0.out", "resid_post", "m0->logits"),
    ],
)
def test_edge_names(source, target, expected):
    from mi.evaluation.mib_methods import autocircuit_edge_to_mib_name

    edge = SimpleNamespace(
        src=SimpleNamespace(name=source), dest=SimpleNamespace(name=target)
    )
    assert autocircuit_edge_to_mib_name(edge) == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Resid Start", ("input", None)),
        ("Resid End", ("logits", None)),
        ("A0.1", ("a0.h1", None)),
        ("A2.5", ("a2.h5", None)),
        ("A0.1.Q", ("a0.h1", "q")),
        ("A2.5.K", ("a2.h5", "k")),
        ("A3.0.V", ("a3.h0", "v")),
        ("MLP 0", ("m0", None)),
        ("MLP 5", ("m5", None)),
        ("Resid Post 0", (None, None)),
        ("Resid Post 3", (None, None)),
        ("a0.h1", ("a0.h1", None)),
        ("a2.h5.q", ("a2.h5", "q")),
        ("a3.h0.k", ("a3.h0", "k")),
        ("a4.h2.v", ("a4.h2", "v")),
        ("input", ("input", None)),
        ("m0.in", ("m0", None)),
        ("m5.out", ("m5", None)),
        ("resid_post", ("logits", None)),
        ("logits", ("logits", None)),
        ("Unknown Node", (None, None)),
    ],
)
def test_node_names(name, expected):
    from mi.evaluation.mib_methods import autocircuit_to_eap_node_name

    assert autocircuit_to_eap_node_name(name) == expected


class TestPatchedEapRuntime:
    def test_restores_runtime_on_error_and_preserves_upstream_evaluation(self):
        import eap.attribute as attr_module
        import eap.evaluate as eval_module
        import eap.utils as utils_module

        from mi.evaluation.mib_methods import patched_eap_runtime

        model = torch.nn.Linear(1, 1, bias=False)
        modules = (utils_module, attr_module, eval_module)
        tokenizers = tuple(module.tokenize_plus for module in modules)
        hooks = tuple(module.make_hooks_and_matrices for module in modules)
        evaluators = (attr_module.evaluate_graph, eval_module.evaluate_graph)
        zeros = torch.zeros

        with (
            pytest.raises(RuntimeError, match="interrupted"),
            patched_eap_runtime(model),
        ):
            assert all(
                module.tokenize_plus is not original
                for module, original in zip(modules, tokenizers)
            )
            assert tuple(module.make_hooks_and_matrices for module in modules) == hooks
            assert (
                attr_module.evaluate_graph,
                eval_module.evaluate_graph,
            ) == evaluators
            for device in ("cuda", torch.device("cuda"), "cpu"):
                assert torch.zeros(2, device=device).device == model.weight.device
            raise RuntimeError("interrupted")

        assert torch.zeros is zeros
        assert tuple(module.tokenize_plus for module in modules) == tokenizers

    @pytest.mark.parametrize("as_list", [False, True])
    def test_pre_tokenized_inputs_and_string_delegation(self, as_list):
        import eap.utils as utils_module

        from mi.evaluation.mib_methods import patched_eap_runtime

        model = torch.nn.Linear(1, 1, bias=False)
        model.tokenizer = object()
        tokens = torch.tensor([[1, 2, 0], [3, 0, 0]])
        mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
        fallback = MagicMock(return_value=object())
        with (
            patch(
                "transformer_lens.utils.get_attention_mask", return_value=mask
            ) as attention_mask,
            patch.object(utils_module, "tokenize_plus", fallback),
            patched_eap_runtime(model),
        ):
            result_tokens, result_mask, lengths, width = utils_module.tokenize_plus(
                model, list(tokens) if as_list else tokens
            )
            assert torch.equal(result_tokens, tokens)
            assert result_tokens.device == model.weight.device
            assert result_mask is mask
            assert lengths.tolist() == [2, 1]
            assert width == 3
            assert (
                utils_module.tokenize_plus(model, ["text"], max_length=7)
                is fallback.return_value
            )

        attention_mask.assert_called_once_with(
            model.tokenizer, result_tokens, prepend_bos=False
        )
        fallback.assert_called_once_with(model, ["text"], max_length=7)
