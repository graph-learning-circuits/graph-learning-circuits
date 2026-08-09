"""Resource policy helpers for scheduler jobs.

Warm-start attribution holds one TransformerLens model, so it takes a single GPU and scales by batch size.
MIB tasks on Qwen-2.5, Gemma-2, and Llama-3.1 keep several model copies alive at once and take the larger resource class.
"""

from __future__ import annotations

import torch

LARGE_NATIVE_GPU_COUNT = 3
SMALL_GPU_COUNT = 1
MIB_GQA_MODEL_PREFIXES = ("qwen2.5", "gemma2", "llama3")
TL_ATTRIBUTION_LAYERS_BY_MODEL = {
    "gpt2": 12,
    "qwen2.5": 24,
    "gemma2": 26,
    "llama3": 32,
}


def required_gpu_count_for_model_task(model_task: str) -> int:
    """Return the SLURM GPU count required for a MIB model-task."""
    return (
        LARGE_NATIVE_GPU_COUNT
        if _model_name_from_task_id(model_task) in MIB_GQA_MODEL_PREFIXES
        else SMALL_GPU_COUNT
    )


def required_gpu_count_for_tl_model_task(task_id: str) -> int:
    """Return the SLURM GPU count for TransformerLens-based MIB jobs.

    Raw feature-bank precompute and held-out line-graph MIB evaluation use
    TransformerLens model parallelism rather than the native three-way
    base/circuit/eval split used by MIB edge-pruning baselines. Gemma-2 and
    Llama-3.1 therefore only need two GPUs here because their layer counts are
    not divisible by three, while Qwen-2.5 still benefits from three.
    """
    return _largest_compatible_tl_device_count(
        task_id,
        required_gpu_count_for_model_task(task_id),
    )


def required_gpu_count_for_attribution_task(benchmark: str, task_id: str) -> int:
    """Return the GPU count required for warm-start attribution precompute."""
    if benchmark != "mib":
        return SMALL_GPU_COUNT
    return SMALL_GPU_COUNT


def slurm_gres_for_gpu_count(gpu_count: int) -> str:
    """Format a GPU count for ``#SBATCH --gres=...``."""
    return f"gpu:{gpu_count}"


def _model_name_from_task_id(task_id: str) -> str:
    return task_id.split("_", 1)[0]


def _largest_compatible_tl_device_count(task_id: str, max_devices: int) -> int:
    """Choose a TransformerLens ``n_devices`` value that keeps layer sharding valid.

    TransformerLens assigns blocks using ``index // (n_layers // n_devices)``. That
    overflows to an invalid device ordinal when ``n_layers`` is not divisible by
    ``n_devices``. Gemma-2-2B (26 layers) and Llama-3.1-8B (32 layers) therefore
    cannot be loaded with ``n_devices=3``.
    """
    if max_devices <= 1:
        return 1

    n_layers = TL_ATTRIBUTION_LAYERS_BY_MODEL.get(_model_name_from_task_id(task_id))
    if n_layers is None:
        return max_devices

    for candidate in range(max_devices, 0, -1):
        if n_layers % candidate == 0:
            return candidate
    return 1


def tl_model_parallel_n_devices(
    benchmark: str,
    task_id: str,
    device: str,
) -> int:
    """Return how many visible CUDA devices TL warm-start attribution should use."""
    if benchmark != "mib":
        return 1
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return 1
    max_devices = min(
        required_gpu_count_for_attribution_task(benchmark, task_id),
        torch.cuda.device_count(),
    )
    return _largest_compatible_tl_device_count(task_id, max_devices)


def tl_model_parallel_n_devices_for_feature_bank(
    task_id: str,
    device: str,
) -> int:
    """Return how many visible CUDA devices raw feature-bank precompute should use."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return 1
    max_devices = min(
        required_gpu_count_for_tl_model_task(task_id),
        torch.cuda.device_count(),
    )
    return _largest_compatible_tl_device_count(task_id, max_devices)
