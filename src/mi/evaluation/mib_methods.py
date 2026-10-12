"""Patch MIB's EAP code for pre-tokenized inputs and convert auto-circuit names to EAP names."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from auto_circuit.types import Edge
    from transformer_lens import HookedTransformer


@contextlib.contextmanager
def patched_eap_runtime(model: HookedTransformer):
    """Adapt EAP to pre-tokenized batches and the model's device."""
    import eap.attribute as attr_module
    import eap.evaluate as eval_module
    import eap.utils as utils_module
    from transformer_lens.utils import get_attention_mask

    modules = (utils_module, attr_module, eval_module)
    original_tokenizers = tuple(module.tokenize_plus for module in modules)
    original_zeros = torch.zeros

    def tokenize_plus(model, inputs, max_length=None):
        if torch.is_tensor(inputs) or (
            isinstance(inputs, list) and len(inputs) > 0 and torch.is_tensor(inputs[0])
        ):
            tokens = inputs if torch.is_tensor(inputs) else torch.stack(inputs)
            tokens = tokens.to(next(model.parameters()).device)
            attention_mask = get_attention_mask(
                model.tokenizer, tokens, prepend_bos=False
            )
            return tokens, attention_mask, attention_mask.sum(1), attention_mask.size(1)
        return original_tokenizers[0](model, inputs, max_length=max_length)

    def zeros(*args, device=None, **kwargs):
        if device == "cuda" or device == torch.device("cuda"):
            device = next(model.parameters()).device
        return original_zeros(*args, device=device, **kwargs)

    try:
        torch.zeros = zeros
        for module in modules:
            module.tokenize_plus = tokenize_plus
        yield
    finally:
        torch.zeros = original_zeros
        for module, tokenizer in zip(modules, original_tokenizers, strict=True):
            module.tokenize_plus = tokenizer


def autocircuit_to_eap_node_name(ac_name: str) -> tuple[str | None, str | None]:
    """Return the EAP node name and the query, key, or value input for a node name.

    The function accepts auto-circuit names, such as ``A0.1.Q``,
    and lowercase names, such as ``a0.h1.q``.
    MLP input and output names map to one EAP node.
    The function returns (None, None) for names without an EAP node,
    such as intermediate residual stream nodes.
    """
    import re

    if ac_name == "Resid Start":
        return "input", None
    if ac_name == "Resid End":
        return "logits", None
    if ac_name == "input":
        return "input", None
    if ac_name in {"logits", "resid_post"}:
        return "logits", None

    attn_qkv_match = re.match(r"A(\d+)\.(\d+)\.([QKV])", ac_name)
    if attn_qkv_match:
        layer, head, qkv = attn_qkv_match.groups()
        return f"a{layer}.h{head}", qkv.lower()

    cached_attn_qkv_match = re.match(r"a(\d+)\.h(\d+)\.([qkv])$", ac_name)
    if cached_attn_qkv_match:
        layer, head, qkv = cached_attn_qkv_match.groups()
        return f"a{layer}.h{head}", qkv

    attn_match = re.match(r"A(\d+)\.(\d+)$", ac_name)
    if attn_match:
        layer, head = attn_match.groups()
        return f"a{layer}.h{head}", None

    cached_attn_match = re.match(r"a(\d+)\.h(\d+)$", ac_name)
    if cached_attn_match:
        layer, head = cached_attn_match.groups()
        return f"a{layer}.h{head}", None

    mlp_match = re.match(r"MLP (\d+)", ac_name)
    if mlp_match:
        layer = mlp_match.group(1)
        return f"m{layer}", None

    cached_mlp_match = re.match(r"m(\d+)(?:\.(?:in|out))?$", ac_name)
    if cached_mlp_match:
        layer = cached_mlp_match.group(1)
        return f"m{layer}", None

    return None, None


def autocircuit_edge_to_mib_name(edge: Edge) -> str:
    """Convert an auto-circuit edge to MIB's `{src}->{dest}` ID.

    For example, `Resid Start -> A0.1.Q` becomes `input->a0.h1<q>`.
    Endpoints without an EAP node keep their auto-circuit names, which MIB does not recognize.
    """

    def _node_to_mib(ac_name: str) -> str:
        eap_name, qkv = autocircuit_to_eap_node_name(ac_name)
        if eap_name is None:
            return ac_name
        if qkv is not None:
            return f"{eap_name}<{qkv}>"
        return eap_name

    return f"{_node_to_mib(edge.src.name)}->{_node_to_mib(edge.dest.name)}"
