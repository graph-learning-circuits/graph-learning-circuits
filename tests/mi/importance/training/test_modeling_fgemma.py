import torch
from transformers import Gemma2Config
from transformers.models.gemma2.modeling_gemma2 import Gemma2ForCausalLM

from mi.importance.training.modeling_fgemma import FGemma2ForCausalLM


def _make_tiny_gemma2_config() -> Gemma2Config:
    return Gemma2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=32,
        sliding_window=16,
        attention_bias=False,
        attn_logit_softcapping=None,
        final_logit_softcapping=None,
        hidden_activation="gelu_pytorch_tanh",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        query_pre_attn_scalar=4,
    )


def _force_all_masks_open(model: FGemma2ForCausalLM) -> None:
    for name, param in model.named_parameters():
        if "log_alpha" in name:
            param.data.fill_(50.0)
    model.set_edge_threshold_for_deterministic(0.5)
    model.set_node_threshold_for_deterministic(0.5)


def test_fgemma2_matches_hf_gemma2_when_all_masks_open():
    config = _make_tiny_gemma2_config()
    torch.manual_seed(0)
    hf_model = Gemma2ForCausalLM(config).eval()

    torch.manual_seed(0)
    factorized_model = FGemma2ForCausalLM(
        config,
        with_embedding_nodes=True,
    ).eval()

    load_result = factorized_model.load_state_dict(hf_model.state_dict(), strict=False)
    assert not load_result.unexpected_keys
    assert load_result.missing_keys

    _force_all_masks_open(factorized_model)

    input_ids = torch.tensor(
        [
            [1, 5, 6, 7, 8, 9],
            [1, 4, 3, 2, 0, 0],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0, 0],
        ],
        dtype=torch.long,
    )

    with torch.no_grad():
        hf_logits = hf_model(input_ids=input_ids, attention_mask=attention_mask).logits
        factorized_logits = factorized_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).logits

    torch.testing.assert_close(factorized_logits, hf_logits, atol=1e-5, rtol=1e-5)
