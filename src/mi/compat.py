"""Patches that let pinned dependency versions work together.

Import this before ``circuits_benchmark`` or ``iit``, since the patches must
be in place when those modules load::

    import mi.compat  # noqa: F401
    from circuits_benchmark.utils.get_cases import get_cases  # now works

- ``torch.Any``: iit reads this attribute, which PyTorch never defined.
- ``Qwen2RotaryEmbedding.forward``: MIB's FQwen2 passes ``seq_len``, which
  transformers 4.45 replaced with ``position_ids``.
  The old calling convention is adapted in place, leaving MIB unedited.
- Gemma 2 and Llama 3 native edge pruning: both are registered under the import
  names MIB expects, and MIB's score-export helpers are taught to read these
  grouped-query models.
- TransformerLens Qwen2.5: TL 2.9.1 knows Qwen2 but not Qwen2.5, which is the
  same architecture under another name.
  Adding the Qwen2.5 names to ``OFFICIAL_MODEL_NAMES`` lets TL read the config
  from Hugging Face unchanged.
- ``TracrOutput``: Tracr's newer compiler returns a wrapper rather than the
  assembled model, so the fields auto-circuit reads are forwarded through it.
"""

import sys
import typing

import torch

# iit library references torch.Any, which was never a standard PyTorch attribute.
if not hasattr(torch, "Any"):
    torch.Any = typing.Any  # type: ignore[attr-defined]

# MIB's FQwen2 calls self.rotary_emb(value_states, seq_len=kv_seq_len),
# but transformers changed the signature to forward(x, position_ids).
# Adapt the old calling convention so MIB's code runs unchanged.
try:
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    import inspect

    if "seq_len" not in inspect.signature(Qwen2RotaryEmbedding.forward).parameters:
        _orig_rope_forward = Qwen2RotaryEmbedding.forward

        def _patched_rope_forward(self, x, position_ids=None, seq_len=None):
            if seq_len is not None and position_ids is None:
                position_ids = torch.arange(seq_len, device=x.device).unsqueeze(0)
            return _orig_rope_forward(self, x, position_ids)

        Qwen2RotaryEmbedding.forward = _patched_rope_forward  # type: ignore[method-assign]
except ImportError:
    pass

try:
    from mi.importance.training import modeling_fgemma as _modeling_fgemma
    from edge_pruning.modeling import modeling_fllama as _modeling_fllama

    sys.modules.setdefault(
        "edge_pruning.modeling.modeling_fgemma", _modeling_fgemma
    )

    try:
        from MIB_circuit_track import utils as _mib_utils

        _mib_utils.MODEL_NAME_TO_MODEL_CLASS.setdefault(
            "gemma2", _modeling_fgemma.FGemma2ForCausalLM
        )
        _mib_utils.MODEL_NAME_TO_MODEL_CLASS.setdefault(
            "llama3", _modeling_fllama.FLlamaForCausalLM
        )
        _mib_utils.MODEL_NAME_TO_FULLNAME.setdefault(
            "llama3", "meta-llama/Llama-3.1-8B"
        )
    except ImportError:
        pass

    try:
        from edge_pruning.importance_scores import logalphas_to_scores as _logalphas_to_scores

        _orig_as_base_model = _logalphas_to_scores._as_base_model
        _orig_extract_edge_scores = _logalphas_to_scores._extract_edge_scores

        def _patched_as_base_model(model):
            if isinstance(model, _modeling_fgemma.FGemma2ForCausalLM):
                return model.model
            if isinstance(model, _modeling_fgemma.FGemma2Model):
                return model
            if isinstance(model, _modeling_fllama.FLlamaForCausalLM):
                return model.model
            if isinstance(model, _modeling_fllama.FLlamaModel):
                return model
            return _orig_as_base_model(model)

        def _patched_extract_edge_scores(model, mode="z_score"):
            if isinstance(model, _modeling_fgemma.FGemma2Model):
                patched_model = _modeling_fgemma.FGemma2Model
                writer_fn = _modeling_fgemma.writer_idx_to_name
                reader_fn = _modeling_fgemma.reader_idx_to_name
            elif isinstance(model, _modeling_fllama.FLlamaModel):
                patched_model = _modeling_fllama.FLlamaModel
                writer_fn = _modeling_fllama.writer_idx_to_name
                reader_fn = _modeling_fllama.reader_idx_to_name
            else:
                return _orig_extract_edge_scores(model, mode=mode)

            orig_fqwen_model = _logalphas_to_scores.FQwen2Model
            orig_writer = _logalphas_to_scores.writer_idx_to_name_fqwen
            orig_reader = _logalphas_to_scores.reader_idx_to_name_fqwen
            try:
                _logalphas_to_scores.FQwen2Model = (
                    orig_fqwen_model,
                    patched_model,
                )
                _logalphas_to_scores.writer_idx_to_name_fqwen = writer_fn
                _logalphas_to_scores.reader_idx_to_name_fqwen = reader_fn
                return _orig_extract_edge_scores(model, mode=mode)
            finally:
                _logalphas_to_scores.FQwen2Model = orig_fqwen_model
                _logalphas_to_scores.writer_idx_to_name_fqwen = orig_writer
                _logalphas_to_scores.reader_idx_to_name_fqwen = orig_reader

        _logalphas_to_scores._as_base_model = _patched_as_base_model
        _logalphas_to_scores._extract_edge_scores = _patched_extract_edge_scores
    except ImportError:
        pass
except ImportError:
    pass

# TransformerLens 2.9.1 supports Qwen2 but not Qwen2.5. Qwen2.5 uses the same
# Qwen2ForCausalLM architecture, so TL's convert_qwen2_weights works unchanged.
# Add Qwen2.5 model names so get_official_model_name() resolves them.
try:
    from transformer_lens.loading_from_pretrained import OFFICIAL_MODEL_NAMES

    _QWEN25_MODELS = [
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-0.5B-Instruct",
    ]
    for _name in _QWEN25_MODELS:
        if _name not in OFFICIAL_MODEL_NAMES:
            OFFICIAL_MODEL_NAMES.append(_name)
except ImportError:
    pass

# Tracr's newer compiler returns a TracrOutput wrapper instead of the assembled
# model directly, while auto-circuit still expects model_config/params on the
# returned object. Forward those attributes so existing callers keep working.
try:
    from tracr.compiler.compiling import TracrOutput as _TracrOutput

    if not hasattr(_TracrOutput, "model_config"):
        _TracrOutput.model_config = property(lambda self: self.model.model_config)  # type: ignore[attr-defined]
    if not hasattr(_TracrOutput, "params"):
        _TracrOutput.params = property(lambda self: self.model.params)  # type: ignore[attr-defined]
    if not hasattr(_TracrOutput, "residual_labels"):
        _TracrOutput.residual_labels = property(  # type: ignore[attr-defined]
            lambda self: self.model.residual_labels
        )
    if not hasattr(_TracrOutput, "input_encoder"):
        _TracrOutput.input_encoder = property(lambda self: self.model.input_encoder)  # type: ignore[attr-defined]
    if not hasattr(_TracrOutput, "output_encoder"):
        _TracrOutput.output_encoder = property(lambda self: self.model.output_encoder)  # type: ignore[attr-defined]
    if not hasattr(_TracrOutput, "apply"):
        _TracrOutput.apply = lambda self, *args, **kwargs: self.model.apply(*args, **kwargs)  # type: ignore[attr-defined]
except ImportError:
    pass
