import torch


class TestTorchAnyPatch:
    def test_torch_any_exists_after_import(self):
        import mi.compat  # noqa: F401

        assert hasattr(torch, "Any")

    def test_torch_any_is_typing_any(self):
        import typing

        import mi.compat  # noqa: F401

        assert torch.Any is typing.Any  # type: ignore[attr-defined]


class TestTracrCompatibilityPatch:
    def test_tracr_output_proxies_assembled_model_fields(self):
        from types import SimpleNamespace

        from tracr.compiler.compiling import TracrOutput

        import mi.compat  # noqa: F401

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
