"""Numerical-stability patches over mib-circuit-track's metrics.

``MIB_circuit_track.metrics.divergence`` computes ``softmax().log()``, which
underflows to zero and then to negative infinity under extreme logits, putting
NaN into the KL divergence.
InterpBench models produce such logits often: it affected roughly 69 percent of
cases.
Recomputing through ``log_softmax`` is the same quantity without the
intermediate underflow.

Call :func:`apply_mib_patches` once before any EAP-IG method.
"""

import torch
import torch.nn.functional as F


_patches_applied = False


def apply_mib_patches():
    """Install the patches, idempotently, and do nothing if MIB is not importable."""
    global _patches_applied
    if _patches_applied:
        return

    try:
        from MIB_circuit_track import metrics
    except ImportError:
        return

    original_get_logit_positions = metrics.get_logit_positions

    def fixed_get_logit_positions(
        logits: torch.Tensor,
        input_length: torch.Tensor,
        position: int = -1,
    ) -> torch.Tensor:
        """Align sequence-length indices with sharded logits before indexing."""
        input_length = input_length.to(logits.device)
        return original_get_logit_positions(logits, input_length, position=position)

    def fixed_divergence(
        circuit_logits: torch.Tensor,
        clean_logits: torch.Tensor,
        input_length: torch.Tensor,
        labels: torch.Tensor,
        divergence_type: str = "kl",
        mean: bool = True,
        loss: bool = True,
    ):
        """KL divergence through ``log_softmax``, so underflow cannot reach the result.

        The JS branch is left on the original implementation.
        """
        circuit_logits = fixed_get_logit_positions(circuit_logits, input_length)
        clean_logits = fixed_get_logit_positions(clean_logits, input_length)

        circuit_log_probs = F.log_softmax(circuit_logits, dim=-1)
        clean_log_probs = F.log_softmax(clean_logits, dim=-1)

        if divergence_type == "kl":
            results = F.kl_div(
                circuit_log_probs, clean_log_probs, log_target=True, reduction="none"
            ).mean(-1)
        elif divergence_type == "js":
            circuit_probs = torch.softmax(circuit_logits, dim=-1)
            clean_probs = torch.softmax(clean_logits, dim=-1)
            results = metrics.js_div(circuit_probs, clean_probs)
        else:
            raise ValueError(
                f"Expected divergence_type of 'kl' or 'js', but got '{divergence_type}'"
            )

        return results.mean() if mean else results

    metrics.get_logit_positions = fixed_get_logit_positions
    metrics.divergence = fixed_divergence
    _patches_applied = True
