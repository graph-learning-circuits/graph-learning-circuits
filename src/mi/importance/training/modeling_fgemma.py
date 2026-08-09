"""Gemma 2 in the factorized form MIB's native edge pruning needs.

Edge pruning wants each reader's input as a sum over the writers upstream of
it, which Gemma 2 breaks: it applies post-attention RMSNorm to the summed
attention output *before* adding it to the residual stream, and a normalized
sum is not the sum of the normalized parts.

So attention head writers store their raw per-head outputs, taken before that
norm, and each reader's input is rebuilt layer by layer by applying the same
normalization the base model would.
MLP outputs have a single writer, so their ``post_feedforward_layernorm`` can
be applied up front and stored already normalized.

None of this modifies the upstream MIB submodule.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import Gemma2Config
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, StaticCache
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.models.gemma2.modeling_gemma2 import Gemma2RotaryEmbedding

from edge_pruning.modeling.modeling_fllama import (
    FLlamaDecoderLayer,
    FLlamaForCausalLM,
    FLlamaForCausalLMOutput,
    FLlamaModel,
    FLlamaModelOutput,
    FLlamaPreTrainedModel,
    get_mask,
    num_edges,
    num_nodes,
    num_readers,
    num_writers,
    reader_idx_to_name,
    repeat_kv,
    writer_idx_to_name,
    writer_name_to_idx,
)


_CONFIG_FOR_DOC = "Gemma2Config"
logger = logging.getLogger(__name__)


def _memory_profile_enabled() -> bool:
    value = os.getenv("MI_MEMORY_PROFILE", "")
    return value.lower() not in {"", "0", "false", "no"}


def _memory_profile_forward_limit() -> int:
    raw = os.getenv("MI_MEMORY_PROFILE_FORWARDS", "3")
    try:
        return max(0, int(raw))
    except ValueError:
        return 3


def _log_cuda_memory(tag: str, tensor: torch.Tensor) -> None:
    if not _memory_profile_enabled() or not tensor.is_cuda:
        return

    device = tensor.device
    try:
        torch.cuda.synchronize(device)
    except Exception:
        pass

    alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
    reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    peak_reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    print(
        f"[cuda-mem] {tag}: "
        f"alloc={alloc:.2f}GiB reserved={reserved:.2f}GiB "
        f"peak_alloc={peak_alloc:.2f}GiB peak_reserved={peak_reserved:.2f}GiB"
    )


class FGemma2RMSNorm(nn.Module):
    """RMSNorm as Gemma defines it, scaling by ``1 + weight``.

    The offset means the zero-initialized weight is the identity, so a
    Llama-shaped implementation loading these weights would scale everything to
    zero.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class FGemma2MLP(nn.Module):
    """Gemma 2 MLP."""

    def __init__(self, config: Gemma2Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[getattr(config, "hidden_activation", "gelu_pytorch_tanh")]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class FGemma2Attention(nn.Module):
    """Factorized eager Gemma 2 attention.

    Returns per-head writer states with shape `[num_heads, batch, seq, hidden]`,
    matching the native edge-pruning writer representation.
    """

    def __init__(self, config: Gemma2Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.scaling = config.query_pre_attn_scalar**-0.5
        self.sliding_window = config.sliding_window if not bool(layer_idx % 2) else None

        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self.rotary_emb = Gemma2RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=self.rope_theta,
        )

    def _apply_headwise_linear(
        self, x: torch.Tensor, weight: torch.Tensor, num_heads: int
    ) -> torch.Tensor:
        # x is (num_q_or_kv_heads, batch, seq, hidden_size)
        # weight is (num_q_or_kv_heads * head_dim, hidden_size)
        weight_ = weight.view(num_heads, self.head_dim, self.hidden_size)
        return torch.einsum("nbld,nhd->bnlh", x, weight_)

    def _apply_output_linear(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # x is (batch, num_heads, seq, head_dim)
        weight_ = weight.view(self.hidden_size, self.num_heads, self.head_dim)
        return torch.einsum("bnlh,dnh->nbld", x, weight_)

    @staticmethod
    def _apply_rotary_pos_emb(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q1, q2 = q[..., : q.shape[-1] // 2], q[..., q.shape[-1] // 2 :]
        k1, k2 = k[..., : k.shape[-1] // 2], k[..., k.shape[-1] // 2 :]
        q_rot = torch.cat((-q2, q1), dim=-1)
        k_rot = torch.cat((-k2, k1), dim=-1)
        return (q * cos) + (q_rot * sin), (k * cos) + (k_rot * sin)

    def forward(
        self,
        q_hidden_states: torch.Tensor,
        k_hidden_states: torch.Tensor,
        v_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        _, bsz, q_len, _ = q_hidden_states.size()

        query_states = self._apply_headwise_linear(
            q_hidden_states, self.q_proj.weight, self.num_heads
        )
        key_states = self._apply_headwise_linear(
            k_hidden_states, self.k_proj.weight, self.num_key_value_heads
        )
        value_states = self._apply_headwise_linear(
            v_hidden_states, self.v_proj.weight, self.num_key_value_heads
        )

        past_key_value = getattr(self, "past_key_value", past_key_value)
        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = self._apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        if past_key_value is not None:
            cache_kwargs = {
                "sin": sin,
                "cos": cos,
                "sliding_window": self.sliding_window,
                "cache_position": cache_position,
            }
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
        if self.config.attn_logit_softcapping is not None:
            attn_weights = attn_weights / self.config.attn_logit_softcapping
            attn_weights = torch.tanh(attn_weights)
            attn_weights = attn_weights * self.config.attn_logit_softcapping

        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )
        attn_weights = nn.functional.dropout(
            attn_weights, p=self.attention_dropout, training=self.training
        )
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = self._apply_output_linear(attn_output, self.o_proj.weight)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


FGEMMA2_ATTENTION_CLASSES = {
    "eager": FGemma2Attention,
    "sdpa": FGemma2Attention,
    "flash_attention_2": FGemma2Attention,
}


class FGemma2DecoderLayer(FLlamaDecoderLayer):
    """Gemma 2 decoder layer with factorized masks."""

    def __init__(
        self,
        config: Gemma2Config,
        layer_idx: int,
        with_embedding_nodes: bool = False,
    ):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.config = config
        self.layer_idx = layer_idx

        self.self_attn = FGEMMA2_ATTENTION_CLASSES[config._attn_implementation](
            config=config, layer_idx=layer_idx
        )
        self.mlp = FGemma2MLP(config)
        self.input_layernorm = FGemma2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = FGemma2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = FGemma2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = FGemma2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.is_sliding = not bool(layer_idx % 2)
        self.sliding_window = config.sliding_window

        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_writers = num_writers(config, with_embedding_nodes=with_embedding_nodes)
        self.num_readers = num_readers(config)
        self.edge_threshold_for_deterministic = None
        self.node_threshold_for_deterministic = None
        self._dtype = self.mlp.gate_proj.weight.dtype

        writer_offset = 1 if with_embedding_nodes else 0
        self.attn_writer_idx = writer_offset + layer_idx * (self.num_heads + 1)
        self.attn_reader_idx = layer_idx * (self.num_heads + 2 * self.num_kv_heads + 1)
        self.mlp_writer_idx = writer_offset + (layer_idx + 1) * (self.num_heads + 1) - 1
        self.mlp_reader_idx = (layer_idx + 1) * (
            self.num_heads + 2 * self.num_kv_heads + 1
        ) - 1

        self.q_read_log_alphas = nn.Parameter(
            torch.empty(self.num_writers, self.num_heads, dtype=self._dtype)
        )
        self.k_read_log_alphas = nn.Parameter(
            torch.empty(self.num_writers, self.num_kv_heads, dtype=self._dtype)
        )
        self.v_read_log_alphas = nn.Parameter(
            torch.empty(self.num_writers, self.num_kv_heads, dtype=self._dtype)
        )
        self.attn_write_log_alphas = nn.Parameter(
            torch.empty(self.num_heads, dtype=self._dtype)
        )
        self.q_read_log_alphas.data.normal_(mean=10.0, std=0.01)
        self.k_read_log_alphas.data.normal_(mean=10.0, std=0.01)
        self.v_read_log_alphas.data.normal_(mean=10.0, std=0.01)
        self.attn_write_log_alphas.data.normal_(mean=10.0, std=0.01)

        attn_read_common_mask = torch.zeros(self.num_writers, dtype=self._dtype)
        attn_read_common_mask[: self.attn_writer_idx] = 1
        self.register_buffer("attn_read_common_mask", attn_read_common_mask.unsqueeze(1))

        attn_write_common_mask = F.pad(
            torch.eye(self.num_heads, dtype=torch.float32).to(self._dtype),
            (
                self.attn_writer_idx,
                self.num_writers - self.attn_writer_idx - self.num_heads,
                0,
                0,
            ),
        )
        self.register_buffer("attn_write_common_mask", attn_write_common_mask)

        self.mlp_read_log_alphas = nn.Parameter(
            torch.empty(self.num_writers, dtype=self._dtype)
        )
        self.mlp_write_log_alphas = nn.Parameter(torch.tensor([0.0], dtype=self._dtype))
        self.mlp_read_log_alphas.data.normal_(mean=10.0, std=0.01)
        self.mlp_write_log_alphas.data.normal_(mean=10.0, std=0.01)

        mlp_read_common_mask = torch.zeros(self.num_writers, dtype=self._dtype)
        mlp_read_common_mask[: self.mlp_writer_idx] = 1
        self.register_buffer("mlp_read_common_mask", mlp_read_common_mask)

        mlp_write_common_mask = torch.zeros((self.num_writers, 1), dtype=self._dtype)
        mlp_write_common_mask[self.mlp_writer_idx, 0] = 1
        self.register_buffer("mlp_write_common_mask", mlp_write_common_mask)


class FGemma2PreTrainedModel(FLlamaPreTrainedModel):
    config_class = Gemma2Config
    _no_split_modules = ["FGemma2DecoderLayer"]


FGemma2ModelOutput = FLlamaModelOutput


class FGemma2Model(FLlamaModel):
    """Factorized Gemma 2 model."""

    def __init__(
        self,
        config: Gemma2Config,
        with_embedding_nodes: bool = False,
        disable_linear_regularization_term: bool = False,
    ):
        FGemma2PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [
                FGemma2DecoderLayer(
                    config, layer_idx, with_embedding_nodes=with_embedding_nodes
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = FGemma2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False

        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_writers = num_writers(config, with_embedding_nodes=with_embedding_nodes)
        self.num_readers = num_readers(config)
        self.num_layers = config.num_hidden_layers
        self.num_edges = num_edges(config, with_embedding_nodes=with_embedding_nodes)
        self.num_nodes = num_nodes(config, with_embedding_nodes=with_embedding_nodes)
        self.edge_threshold_for_deterministic = None
        self.node_threshold_for_deterministic = None
        self._dtype = self.norm.weight.dtype
        self.with_embedding_nodes = with_embedding_nodes

        if self.with_embedding_nodes:
            self.token_write_log_alpha = nn.Parameter(
                torch.tensor([0.0], dtype=self._dtype)
            )
            self.token_write_log_alpha.data.normal_(mean=10.0, std=0.01)

            token_write_mask = torch.zeros(self.num_writers, dtype=self._dtype)
            token_write_mask[0] = 1
            self.register_buffer("token_write_mask", token_write_mask)

        self.final_read_log_alphas = nn.Parameter(
            torch.empty(self.num_writers, dtype=self._dtype)
        )
        self.final_read_log_alphas.data.normal_(mean=10.0, std=0.01)

        if disable_linear_regularization_term:
            self.sparsity_lambda_edges_1 = torch.tensor([0.0], dtype=self._dtype)
            self.sparsity_lambda_nodes_1 = torch.tensor([0.0], dtype=self._dtype)
        else:
            self.sparsity_lambda_edges_1 = nn.Parameter(
                torch.tensor([0.0], dtype=self._dtype)
            )
            self.sparsity_lambda_nodes_1 = nn.Parameter(
                torch.tensor([0.0], dtype=self._dtype)
            )
        self.sparsity_lambda_edges_2 = nn.Parameter(
            torch.tensor([0.0], dtype=self._dtype)
        )
        self.sparsity_lambda_nodes_2 = nn.Parameter(
            torch.tensor([0.0], dtype=self._dtype)
        )

        self.post_init()

    def _blend_attention_heads(
        self,
        clean_heads: torch.Tensor,
        corr_heads: Optional[torch.Tensor],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # clean_heads: [src_heads, batch, pos, hidden]
        # mask: [src_heads, target]
        result = torch.einsum("hbsd,ht->tbsd", clean_heads, mask)
        if corr_heads is not None:
            result = result + torch.einsum("hbsd,ht->tbsd", corr_heads, 1 - mask)
        return result

    def _blend_single_writer(
        self,
        clean_writer: torch.Tensor,
        corr_writer: Optional[torch.Tensor],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        result = clean_writer.unsqueeze(0) * mask.view(-1, 1, 1, 1)
        if corr_writer is not None:
            result = result + corr_writer.unsqueeze(0) * (1 - mask).view(-1, 1, 1, 1)
        return result

    def _reconstruct_reader_input(
        self,
        reader_mask: torch.Tensor,
        prev_limit: int,
        writer_states: torch.Tensor,
        corr_x: Optional[torch.Tensor] = None,
        embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # reader_mask: [n_writers] or [n_writers, target]
        if reader_mask.ndim == 1:
            reader_mask = reader_mask.unsqueeze(1)
            squeeze = True
        else:
            squeeze = False

        _, batch_size, seq_len, hidden_size = writer_states.shape
        target_count = reader_mask.shape[1]
        result = torch.zeros(
            target_count,
            batch_size,
            seq_len,
            hidden_size,
            dtype=writer_states.dtype,
            device=writer_states.device,
        )

        writer_offset = 1 if self.with_embedding_nodes else 0
        if self.with_embedding_nodes and prev_limit > 0:
            clean_embed = writer_states[0]
            corr_embed = corr_x[0] if corr_x is not None else None
            result = result + self._blend_single_writer(
                clean_embed, corr_embed, reader_mask[0]
            )
        elif not self.with_embedding_nodes and embeds is not None:
            result = result + embeds.unsqueeze(0)

        for source_layer_idx in range(self.num_layers):
            attn_start = writer_offset + source_layer_idx * (self.num_heads + 1)
            if attn_start >= prev_limit:
                break

            attn_end = min(attn_start + self.num_heads, prev_limit)
            attn_mask = reader_mask[attn_start:attn_end]
            layer = self.layers[source_layer_idx]
            clean_heads = writer_states[attn_start:attn_end]
            corr_heads = corr_x[attn_start:attn_end] if corr_x is not None else None
            attn_sum = self._blend_attention_heads(clean_heads, corr_heads, attn_mask)
            if layer.self_attn.o_proj.bias is not None:
                if corr_x is not None:
                    bias_mask = torch.ones(target_count, device=attn_sum.device, dtype=attn_sum.dtype)
                else:
                    bias_mask = attn_mask.any(dim=0).to(attn_sum.dtype)
                attn_sum = attn_sum + layer.self_attn.o_proj.bias.view(
                    1, 1, 1, -1
                ) * bias_mask.view(-1, 1, 1, 1)
            result = result + layer.post_attention_layernorm(attn_sum)

            mlp_idx = attn_start + self.num_heads
            if mlp_idx < prev_limit:
                clean_mlp = writer_states[mlp_idx]
                corr_mlp = corr_x[mlp_idx] if corr_x is not None else None
                result = result + self._blend_single_writer(
                    clean_mlp, corr_mlp, reader_mask[mlp_idx]
                )

        return result.squeeze(0) if squeeze else result

    def read(self, x, corr_x=None, embeds=None):
        z = get_mask(
            self.final_read_log_alphas,
            training=self.training,
            threshold_for_deterministic=self.edge_threshold_for_deterministic,
        )
        x_z = self._reconstruct_reader_input(
            z,
            prev_limit=self.num_writers,
            writer_states=x,
            corr_x=corr_x,
            embeds=embeds,
        )
        z_edges_sum = torch.sum(z)
        return x_z, z_edges_sum

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        target_edge_sparsity: Optional[float] = None,
        target_node_sparsity: Optional[float] = None,
        corr_x=None,
        output_writer_states: Optional[bool] = False,
    ) -> Union[Tuple, FGemma2ModelOutput]:
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if self.gradient_checkpointing and self.training and use_cache:
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        profile_this_forward = False
        if _memory_profile_enabled() and inputs_embeds.is_cuda:
            remaining = getattr(self, "_memory_profile_remaining", None)
            if remaining is None:
                remaining = _memory_profile_forward_limit()
            if remaining > 0:
                profile_this_forward = True
                self._memory_profile_remaining = remaining - 1
                torch.cuda.reset_peak_memory_stats(inputs_embeds.device)

        normalizer = torch.tensor(self.config.hidden_size**0.5, dtype=inputs_embeds.dtype)
        inputs_embeds = inputs_embeds * normalizer
        if profile_this_forward:
            forward_kind = "corr" if corr_x is not None else "clean"
            _log_cuda_memory(
                f"FGemma2Model start train={self.training} kind={forward_kind} "
                f"writer_states={bool(output_writer_states)} use_cache={bool(use_cache)}",
                inputs_embeds,
            )

        past_seen_tokens = 0
        if use_cache:
            if not isinstance(past_key_values, StaticCache):
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
                past_seen_tokens = past_key_values.get_seq_length()

        if cache_position is None:
            if isinstance(past_key_values, StaticCache):
                raise ValueError("cache_position is a required argument when using StaticCache.")
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = self._update_causal_mask(
            attention_mask,
            inputs_embeds,
            cache_position,
            past_seen_tokens + inputs_embeds.shape[1],
        )

        hidden_states, embeds, z_nodes_sum = self.write(inputs_embeds, corr_x=corr_x)
        z_edges_sum = 0
        if profile_this_forward:
            _log_cuda_memory("FGemma2Model after write", hidden_states)

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        for layer_idx, decoder_layer in enumerate(self.layers):
            if profile_this_forward:
                _log_cuda_memory(f"FGemma2Model layer={layer_idx} start", hidden_states)

            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            residual = hidden_states

            q_m = get_mask(
                decoder_layer.q_read_log_alphas,
                training=self.training,
                threshold_for_deterministic=decoder_layer.edge_threshold_for_deterministic,
            )
            k_m = get_mask(
                decoder_layer.k_read_log_alphas,
                training=self.training,
                threshold_for_deterministic=decoder_layer.edge_threshold_for_deterministic,
            )
            v_m = get_mask(
                decoder_layer.v_read_log_alphas,
                training=self.training,
                threshold_for_deterministic=decoder_layer.edge_threshold_for_deterministic,
            )

            q_z = q_m * decoder_layer.attn_read_common_mask
            k_z = k_m * decoder_layer.attn_read_common_mask
            v_z = v_m * decoder_layer.attn_read_common_mask

            q_hidden_states = self._reconstruct_reader_input(
                q_z,
                prev_limit=decoder_layer.attn_writer_idx,
                writer_states=hidden_states,
                corr_x=corr_x,
                embeds=embeds,
            )
            k_hidden_states = self._reconstruct_reader_input(
                k_z,
                prev_limit=decoder_layer.attn_writer_idx,
                writer_states=hidden_states,
                corr_x=corr_x,
                embeds=embeds,
            )
            v_hidden_states = self._reconstruct_reader_input(
                v_z,
                prev_limit=decoder_layer.attn_writer_idx,
                writer_states=hidden_states,
                corr_x=corr_x,
                embeds=embeds,
            )
            z_attn_edges_sum = torch.sum(q_z) + torch.sum(k_z) + torch.sum(v_z)

            q_hidden_states = decoder_layer.input_layernorm(q_hidden_states)
            k_hidden_states = decoder_layer.input_layernorm(k_hidden_states)
            v_hidden_states = decoder_layer.input_layernorm(v_hidden_states)

            layer_attention_mask = causal_mask
            if decoder_layer.is_sliding and layer_attention_mask is not None:
                if self.config._attn_implementation == "flash_attention_2":
                    if past_key_values is not None:
                        layer_attention_mask = layer_attention_mask[:, -decoder_layer.sliding_window :]
                else:
                    min_dtype = torch.finfo(q_hidden_states.dtype).min
                    sliding_window_mask = torch.tril(
                        torch.ones_like(layer_attention_mask, dtype=torch.bool),
                        diagonal=-decoder_layer.sliding_window,
                    )
                    layer_attention_mask = torch.where(
                        sliding_window_mask, min_dtype, layer_attention_mask
                    )
                    if layer_attention_mask.shape[-1] <= 1:
                        layer_attention_mask = layer_attention_mask[
                            :, :, :, -decoder_layer.sliding_window :
                        ]

            layer_outputs = decoder_layer.self_attn(
                q_hidden_states=q_hidden_states,
                k_hidden_states=k_hidden_states,
                v_hidden_states=v_hidden_states,
                attention_mask=layer_attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
            )
            attn_writer_states, self_attn_weights, present_key_value = layer_outputs

            hidden_states, z_attn_nodes_sum = decoder_layer.attn_write(
                residual, attn_writer_states, corr_x=corr_x
            )
            residual = hidden_states
            if profile_this_forward:
                _log_cuda_memory(f"FGemma2Model layer={layer_idx} after_attn_write", hidden_states)

            mlp_m = get_mask(
                decoder_layer.mlp_read_log_alphas,
                training=self.training,
                threshold_for_deterministic=decoder_layer.edge_threshold_for_deterministic,
            )
            mlp_z = mlp_m * decoder_layer.mlp_read_common_mask
            mlp_hidden_states = self._reconstruct_reader_input(
                mlp_z,
                prev_limit=decoder_layer.mlp_writer_idx,
                writer_states=hidden_states,
                corr_x=corr_x,
                embeds=embeds,
            )
            z_mlp_edges_sum = torch.sum(mlp_z)

            mlp_hidden_states = decoder_layer.pre_feedforward_layernorm(mlp_hidden_states)
            mlp_hidden_states = decoder_layer.mlp(mlp_hidden_states)
            mlp_hidden_states = decoder_layer.post_feedforward_layernorm(mlp_hidden_states)

            hidden_states, z_mlp_nodes_sum = decoder_layer.mlp_write(
                residual, mlp_hidden_states, corr_x=corr_x
            )
            if profile_this_forward:
                _log_cuda_memory(f"FGemma2Model layer={layer_idx} after_mlp_write", hidden_states)

            z_edges_sum = z_edges_sum + z_attn_edges_sum + z_mlp_edges_sum
            z_nodes_sum = z_nodes_sum + z_attn_nodes_sum + z_mlp_nodes_sum

            if use_cache:
                next_decoder_cache = present_key_value

            if output_attentions:
                all_self_attns += (self_attn_weights,)

        writer_states = hidden_states if output_writer_states else None

        hidden_states, z_final_edges_sum = self.read(
            hidden_states, corr_x=corr_x, embeds=embeds
        )
        z_edges_sum = z_edges_sum + z_final_edges_sum
        hidden_states = self.norm(hidden_states)
        if profile_this_forward:
            _log_cuda_memory("FGemma2Model after final norm", hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        model_edge_sparsity = 1 - (z_edges_sum / self.num_edges)
        model_node_sparsity = 1 - (z_nodes_sum / self.num_nodes)

        edge_loss = None
        if target_edge_sparsity is not None:
            edge_loss = (
                self.sparsity_lambda_edges_1.reshape([])
                * (model_edge_sparsity - target_edge_sparsity)
                + self.sparsity_lambda_edges_2.reshape([])
                * (model_edge_sparsity - target_edge_sparsity) ** 2
            )

        node_loss = None
        if target_node_sparsity is not None:
            node_loss = (
                self.sparsity_lambda_nodes_1.reshape([])
                * (model_node_sparsity - target_node_sparsity)
                + self.sparsity_lambda_nodes_2.reshape([])
                * (model_node_sparsity - target_node_sparsity) ** 2
            )

        next_cache = None
        if use_cache:
            next_cache = (
                next_decoder_cache.to_legacy_cache()
                if isinstance(next_decoder_cache, Cache)
                else next_decoder_cache
            )

        if target_edge_sparsity is not None:
            target_edge_sparsity = torch.tensor(
                target_edge_sparsity,
                device=model_edge_sparsity.device,
                dtype=model_edge_sparsity.dtype,
            )
        if target_node_sparsity is not None:
            target_node_sparsity = torch.tensor(
                target_node_sparsity,
                device=model_node_sparsity.device,
                dtype=model_node_sparsity.dtype,
            )
        if profile_this_forward:
            _log_cuda_memory("FGemma2Model end", hidden_states)

        if not return_dict:
            return tuple(
                v
                for v in [
                    hidden_states,
                    next_cache,
                    all_hidden_states,
                    all_self_attns,
                    writer_states,
                    target_edge_sparsity,
                    target_node_sparsity,
                    model_edge_sparsity,
                    model_node_sparsity,
                    edge_loss,
                    node_loss,
                ]
                if v is not None
            )
        return FGemma2ModelOutput(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            writer_states=writer_states,
            target_edge_sparsity=target_edge_sparsity,
            target_node_sparsity=target_node_sparsity,
            model_edge_sparsity=model_edge_sparsity,
            model_node_sparsity=model_node_sparsity,
            edge_loss=edge_loss,
            node_loss=node_loss,
        )

    def _update_causal_mask(self, attention_mask, input_tensor, cache_position, current_length):
        dtype, device = input_tensor.dtype, input_tensor.device
        min_dtype = torch.finfo(dtype).min
        sequence_length = input_tensor.shape[1]
        if hasattr(getattr(self.layers[0], "self_attn", {}), "past_key_value"):
            target_length = self.config.max_position_embeddings
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else current_length + 1
            )

        causal_mask = torch.full(
            (sequence_length, target_length),
            fill_value=min_dtype,
            dtype=dtype,
            device=device,
        )
        if sequence_length != 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)
        causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(input_tensor.shape[0], 1, -1, -1)

        if attention_mask is not None:
            causal_mask = causal_mask.clone()
            if attention_mask.dim() == 2:
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[..., :mask_length].eq(0.0) * attention_mask[
                    :, None, None, :
                ].eq(0.0)
                causal_mask[..., :mask_length] = causal_mask[..., :mask_length].masked_fill(
                    padding_mask, min_dtype
                )
            elif attention_mask.dim() == 4:
                if attention_mask.shape[-2] < cache_position[0] + sequence_length:
                    offset = cache_position[0]
                else:
                    offset = 0
                mask_shape = attention_mask.shape
                mask_slice = (attention_mask.eq(0.0)).to(dtype=dtype) * min_dtype
                causal_mask[
                    : mask_shape[0],
                    : mask_shape[1],
                    offset : mask_shape[2] + offset,
                    : mask_shape[3],
                ] = mask_slice

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type == "cuda"
        ):
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

        return causal_mask


FGemma2ForCausalLMOutput = FLlamaForCausalLMOutput


class FGemma2ForCausalLM(FLlamaForCausalLM):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(
        self,
        config: Gemma2Config,
        with_embedding_nodes: bool = False,
        disable_linear_regularization_term: bool = False,
    ):
        FGemma2PreTrainedModel.__init__(self, config)
        self.model = FGemma2Model(
            config,
            with_embedding_nodes=with_embedding_nodes,
            disable_linear_regularization_term=disable_linear_regularization_term,
        )
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        target_edge_sparsity: Optional[float] = None,
        target_node_sparsity: Optional[float] = None,
        corr_x=None,
        output_writer_states: Optional[bool] = False,
        num_logits_to_keep: int = 0,
    ) -> Union[Tuple, FGemma2ForCausalLMOutput]:
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            target_edge_sparsity=target_edge_sparsity,
            target_node_sparsity=target_node_sparsity,
            corr_x=corr_x,
            output_writer_states=output_writer_states,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :] if num_logits_to_keep else hidden_states)
        if self.config.final_logit_softcapping is not None:
            logits = logits / self.config.final_logit_softcapping
            logits = torch.tanh(logits)
            logits = logits * self.config.final_logit_softcapping
        logits = logits.float()

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return FGemma2ForCausalLMOutput(
            lm_loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            writer_states=outputs.writer_states,
            target_edge_sparsity=outputs.target_edge_sparsity,
            target_node_sparsity=outputs.target_node_sparsity,
            model_edge_sparsity=outputs.model_edge_sparsity,
            model_node_sparsity=outputs.model_node_sparsity,
            edge_loss=outputs.edge_loss,
            node_loss=outputs.node_loss,
        )
