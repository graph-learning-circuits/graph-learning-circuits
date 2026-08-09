import torch
from edge_pruning.importance_scores import logalphas_to_scores
from edge_pruning.modeling.modeling_fllama import FLlamaForCausalLM, FLlamaModel
from MIB_circuit_track import utils as mib_utils


class TestTorchAnyPatch:

    def test_torch_any_exists_after_import(self):
        import mi.compat  # noqa: F401
        assert hasattr(torch, "Any")

    def test_torch_any_is_typing_any(self):
        import typing

        import mi.compat  # noqa: F401
        assert torch.Any is typing.Any  # type: ignore[attr-defined]


class TestNativeScoreExportPatches:

    def test_llama3_registered_in_mib_utils(self):
        import mi.compat  # noqa: F401

        assert mib_utils.MODEL_NAME_TO_FULLNAME["llama3"] == "meta-llama/Llama-3.1-8B"
        assert mib_utils.MODEL_NAME_TO_MODEL_CLASS["llama3"] is FLlamaForCausalLM

    def test_llama_as_base_model_unwraps_causal_lm(self):
        base_model = object.__new__(FLlamaModel)
        causal_lm = object.__new__(FLlamaForCausalLM)
        object.__setattr__(causal_lm, "model", base_model)

        assert logalphas_to_scores._as_base_model(causal_lm) is base_model

    def test_llama_as_base_model_accepts_base_model(self):
        base_model = object.__new__(FLlamaModel)

        assert logalphas_to_scores._as_base_model(base_model) is base_model


class TestTracrCompatibilityPatch:

    def test_tracr_output_proxies_assembled_model_fields(self):
        import mi.compat  # noqa: F401
        from types import SimpleNamespace
        from tracr.compiler.compiling import TracrOutput

        assembled = SimpleNamespace(
            model_config="cfg",
            params={"weights": 1},
            residual_labels=["r0"],
            input_encoder="enc_in",
            output_encoder="enc_out",
            apply=lambda *args, **kwargs: ("ok", args, kwargs),
        )
        wrapped = TracrOutput(model=assembled, graph=None, craft_model=None)

        assert wrapped.model_config == "cfg"
        assert wrapped.params == {"weights": 1}
        assert wrapped.residual_labels == ["r0"]
        assert wrapped.input_encoder == "enc_in"
        assert wrapped.output_encoder == "enc_out"
        assert wrapped.apply(1, foo=2)[0] == "ok"
