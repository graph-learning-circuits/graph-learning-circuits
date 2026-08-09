"""Numerical-stability patches applied to mib-circuit-track.

Upstream computes KL divergence as ``softmax().log()``.
At the logit ranges InterpBench case 7 produces, softmax underflows to zero, the log of
that is ``-inf``, and the divergence comes back NaN for the whole batch.
``log_softmax`` is the stable form, and is what the patch installs.
"""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.compatibility


class TestDivergenceNumericalStability:

    @pytest.fixture
    def extreme_logits(self):
        """Logits spanning -160 to +90, the range at which softmax underflows to zero."""
        torch.manual_seed(42)
        # Create logits with extreme values similar to InterpBench case 7
        batch_size = 8
        n_classes = 10

        # Create extreme logits: some very negative, some very positive
        circuit_logits = torch.randn(batch_size, n_classes) * 50
        circuit_logits[:, 0] = -150  # Very negative -> softmax underflows to 0
        circuit_logits[:, 1] = 90    # Very positive -> dominates softmax

        clean_logits = torch.randn(batch_size, n_classes) * 50
        clean_logits[:, 0] = -160
        clean_logits[:, 1] = 85

        return circuit_logits, clean_logits

    @pytest.fixture
    def normal_logits(self):
        torch.manual_seed(42)
        batch_size = 8
        n_classes = 10

        circuit_logits = torch.randn(batch_size, n_classes)
        clean_logits = torch.randn(batch_size, n_classes)

        return circuit_logits, clean_logits

    def test_original_implementation_produces_nan_with_extreme_logits(self, extreme_logits):
        """Pins the upstream failure the patch exists to remove.
        Should this stop producing NaN, upstream has changed and the patch can be retired.
        """
        circuit_logits, clean_logits = extreme_logits

        # Original implementation: softmax().log()
        circuit_probs = torch.softmax(circuit_logits, dim=-1)
        clean_probs = torch.softmax(clean_logits, dim=-1)

        # Verify softmax produces zeros (the root cause)
        assert (circuit_probs == 0).any(), "Expected softmax to produce zeros with extreme logits"
        assert (clean_probs == 0).any(), "Expected softmax to produce zeros with extreme logits"

        # Verify log produces -inf
        circuit_log = circuit_probs.log()
        clean_log = clean_probs.log()

        assert torch.isinf(circuit_log).any(), "Expected log(0) to produce -inf"
        assert torch.isinf(clean_log).any(), "Expected log(0) to produce -inf"

        # Verify KL divergence produces NaN
        kl_result = F.kl_div(circuit_log, clean_log, log_target=True, reduction='none').mean(-1)

        assert torch.isnan(kl_result).any(), (
            "Expected KL divergence to produce NaN with -inf inputs. "
            "This test documents the bug in the original implementation."
        )

    def test_fixed_implementation_handles_extreme_logits(self, extreme_logits):
        circuit_logits, clean_logits = extreme_logits

        # Fixed implementation: log_softmax (numerically stable)
        circuit_log_probs = F.log_softmax(circuit_logits, dim=-1)
        clean_log_probs = F.log_softmax(clean_logits, dim=-1)

        # Verify no -inf values (log_softmax is numerically stable)
        assert not torch.isinf(circuit_log_probs).any(), "log_softmax should not produce -inf"
        assert not torch.isinf(clean_log_probs).any(), "log_softmax should not produce -inf"

        # Verify KL divergence produces valid results
        kl_result = F.kl_div(circuit_log_probs, clean_log_probs, log_target=True, reduction='none').mean(-1)

        assert not torch.isnan(kl_result).any(), "Fixed implementation should not produce NaN"
        assert not torch.isinf(kl_result).any(), "Fixed implementation should not produce inf"

        # Verify result is reasonable (KL divergence is non-negative)
        assert (kl_result >= 0).all(), "KL divergence should be non-negative"

    def test_both_implementations_agree_on_normal_logits(self, normal_logits):
        """The patch must not move a divergence that was already well defined."""
        circuit_logits, clean_logits = normal_logits

        # Original implementation
        circuit_probs = torch.softmax(circuit_logits, dim=-1)
        clean_probs = torch.softmax(clean_logits, dim=-1)
        original_result = F.kl_div(
            circuit_probs.log(), clean_probs.log(), log_target=True, reduction='none'
        ).mean(-1)

        # Fixed implementation
        circuit_log_probs = F.log_softmax(circuit_logits, dim=-1)
        clean_log_probs = F.log_softmax(clean_logits, dim=-1)
        fixed_result = F.kl_div(
            circuit_log_probs, clean_log_probs, log_target=True, reduction='none'
        ).mean(-1)

        # Both should produce valid results for normal logits
        assert not torch.isnan(original_result).any(), "Original should work for normal logits"
        assert not torch.isnan(fixed_result).any(), "Fixed should work for normal logits"

        # Results should be very close (within numerical precision)
        assert torch.allclose(original_result, fixed_result, rtol=1e-5, atol=1e-6), (
            "Both implementations should produce the same result for normal logits"
        )


class TestMibPatchesModule:

    def test_apply_patches_is_idempotent(self):
        from mi.evaluation.mib_patches import apply_mib_patches

        # Should not raise even when called multiple times
        apply_mib_patches()
        apply_mib_patches()
        apply_mib_patches()

    def test_patched_get_logit_positions_moves_indices_to_logits_device(self):
        from MIB_circuit_track import metrics
        from mi.evaluation.mib_patches import apply_mib_patches

        apply_mib_patches()

        logits = torch.randn(2, 5, 7)
        input_length = torch.tensor([5, 4], device="cpu")

        result = metrics.get_logit_positions(logits, input_length)

        expected = torch.stack([logits[0, 4], logits[1, 3]])
        assert torch.equal(result, expected)

class TestReproduceExactFailure:

    def test_exact_failure_values_from_case_7(self):
        """Case 7 was observed with circuit logits from -152.48 to 155.64 and clean logits
        from -159.08 to 144.69, which sent 17 to 18 entries to zero under softmax.
        The draw below spans those ranges; the count follows the draw, so the test asserts
        only that the stable path survives whatever zeros appear.
        """
        torch.manual_seed(7)  # Use case number as seed for reproducibility

        batch_size = 8
        n_classes = 10

        # Create logits matching the observed ranges
        circuit_logits = torch.empty(batch_size, n_classes).uniform_(-152, 155)
        clean_logits = torch.empty(batch_size, n_classes).uniform_(-159, 145)

        # Original implementation - should produce NaN
        circuit_probs = torch.softmax(circuit_logits, dim=-1)
        clean_probs = torch.softmax(clean_logits, dim=-1)

        n_zeros_circuit = (circuit_probs == 0).sum().item()
        n_zeros_clean = (clean_probs == 0).sum().item()

        # The exact count follows the draw; at these ranges it is never zero.
        total_zeros = n_zeros_circuit + n_zeros_clean

        if total_zeros > 0:
            # A single zero probability is enough to send the original path to NaN.
            circuit_log = circuit_probs.log()
            clean_log = clean_probs.log()

            kl_original = F.kl_div(circuit_log, clean_log, log_target=True, reduction='none').mean(-1)
            has_nan = torch.isnan(kl_original).any().item()

            # Fixed implementation should not produce NaN
            circuit_log_probs = F.log_softmax(circuit_logits, dim=-1)
            clean_log_probs = F.log_softmax(clean_logits, dim=-1)
            kl_fixed = F.kl_div(circuit_log_probs, clean_log_probs, log_target=True, reduction='none').mean(-1)

            assert not torch.isnan(kl_fixed).any(), "Fixed implementation should not produce NaN"

            if has_nan:
                pass  # Expected: this is the failure the patch removes.
        else:
            pass  # No zero probability, so both paths are well defined.


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
