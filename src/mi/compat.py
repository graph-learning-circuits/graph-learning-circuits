"""Compatibility patches for the pinned InterpBench dependencies.

Import this before IIT or auto-circuit.
"""

import typing

import torch

# IIT reads torch.Any, which PyTorch does not define.
if not hasattr(torch, "Any"):
    torch.Any = typing.Any  # type: ignore[attr-defined]

# auto-circuit reads model fields from Tracr's compiler output, so forward them.
try:
    from tracr.compiler.compiling import TracrOutput as _TracrOutput

    for _field in (
        "model_config",
        "params",
        "residual_labels",
        "input_encoder",
        "output_encoder",
    ):
        if not hasattr(_TracrOutput, _field):
            setattr(
                _TracrOutput,
                _field,
                property(lambda self, field=_field: getattr(self.model, field)),
            )
    if not hasattr(_TracrOutput, "apply"):
        _TracrOutput.apply = lambda self, *args, **kwargs: self.model.apply(
            *args, **kwargs
        )  # type: ignore[attr-defined]
except ImportError:
    pass
