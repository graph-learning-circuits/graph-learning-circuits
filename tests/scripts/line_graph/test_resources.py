from unittest.mock import patch

from scripts.line_graph.resources import (
    required_gpu_count_for_tl_model_task,
    tl_model_parallel_n_devices,
    tl_model_parallel_n_devices_for_feature_bank,
)


class TestTLModelParallelNDevices:

    @patch("scripts.line_graph.resources.torch.cuda.device_count", return_value=3)
    @patch("scripts.line_graph.resources.torch.cuda.is_available", return_value=True)
    def test_qwen_phase0_stays_on_single_gpu(self, _mock_available, _mock_count):
        assert tl_model_parallel_n_devices("mib", "qwen2.5_ioi", "cuda") == 1

    @patch("scripts.line_graph.resources.torch.cuda.device_count", return_value=3)
    @patch("scripts.line_graph.resources.torch.cuda.is_available", return_value=True)
    def test_gemma_phase0_stays_on_single_gpu(
        self,
        _mock_available,
        _mock_count,
    ):
        assert tl_model_parallel_n_devices("mib", "gemma2_ioi", "cuda") == 1

    @patch("scripts.line_graph.resources.torch.cuda.device_count", return_value=3)
    @patch("scripts.line_graph.resources.torch.cuda.is_available", return_value=True)
    def test_llama_phase0_stays_on_single_gpu(
        self,
        _mock_available,
        _mock_count,
    ):
        assert tl_model_parallel_n_devices("mib", "llama3_ioi", "cuda") == 1

    @patch("scripts.line_graph.resources.torch.cuda.is_available", return_value=False)
    def test_returns_one_when_cuda_is_unavailable(self, _mock_available):
        assert tl_model_parallel_n_devices("mib", "qwen2.5_ioi", "cuda") == 1


class TestTLModelParallelNDevicesForFeatureBank:

    @patch("scripts.line_graph.resources.torch.cuda.device_count", return_value=3)
    @patch("scripts.line_graph.resources.torch.cuda.is_available", return_value=True)
    def test_qwen_feature_bank_uses_three_gpus(self, _mock_available, _mock_count):
        assert tl_model_parallel_n_devices_for_feature_bank("qwen2.5_ioi", "cuda") == 3

    @patch("scripts.line_graph.resources.torch.cuda.device_count", return_value=3)
    @patch("scripts.line_graph.resources.torch.cuda.is_available", return_value=True)
    def test_gemma_feature_bank_uses_largest_valid_divisor(
        self,
        _mock_available,
        _mock_count,
    ):
        assert tl_model_parallel_n_devices_for_feature_bank("gemma2_ioi", "cuda") == 2

    @patch("scripts.line_graph.resources.torch.cuda.device_count", return_value=3)
    @patch("scripts.line_graph.resources.torch.cuda.is_available", return_value=True)
    def test_llama_feature_bank_uses_largest_valid_divisor(
        self,
        _mock_available,
        _mock_count,
    ):
        assert tl_model_parallel_n_devices_for_feature_bank("llama3_ioi", "cuda") == 2

    @patch("scripts.line_graph.resources.torch.cuda.is_available", return_value=False)
    def test_returns_one_without_cuda(self, _mock_available):
        assert tl_model_parallel_n_devices_for_feature_bank("qwen2.5_ioi", "cuda") == 1


def test_required_gpu_count_for_tl_model_task_matches_tl_sharding_policy():
    assert required_gpu_count_for_tl_model_task("interpbench_ioi") == 1
    assert required_gpu_count_for_tl_model_task("gpt2_ioi") == 1
    assert required_gpu_count_for_tl_model_task("qwen2.5_ioi") == 3
    assert required_gpu_count_for_tl_model_task("gemma2_ioi") == 2
    assert required_gpu_count_for_tl_model_task("llama3_ioi") == 2
