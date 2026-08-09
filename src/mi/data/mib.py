"""Loading MIB benchmark tasks through mib-circuit-track's data pipeline.

The Mechanistic Interpretability Benchmark pairs real language models (GPT-2,
Qwen-2.5, Gemma-2, Llama-3.1) with the IOI, MCQA, arithmetic, and ARC tasks.
Only its ``interpbench`` model carries a ground-truth circuit, so every other
task is scored behaviorally with CPR and CMD rather than AUROC.

Needs the mib-circuit-track submodule on ``PYTHONPATH``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Literal, Optional, Tuple

import torch
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer
    from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

# Model name mappings (from mib-circuit-track/MIB_circuit_track/utils.py)
MODEL_REGISTRY = {
    "interpbench": "mib-bench/interpbench",  # MIB's synthetic model with ground truth
    "gpt2": "gpt2-small",
    "qwen2.5": "Qwen/Qwen2.5-0.5B",
    "gemma2": "google/gemma-2-2b",
    "llama3": "meta-llama/Llama-3.1-8B",
}

MIB_MODEL_METADATA: Dict[str, Dict[str, int]] = {
    "interpbench": {},
    "gpt2": {
        "parameter_count": 124_439_808,
        "n_layers": 12,
        "n_heads": 12,
        "d_model": 768,
        "d_mlp": 3072,
        "n_ctx": 1024,
        "d_vocab": 50_257,
    },
    "qwen2.5": {
        "parameter_count": 494_032_768,
        "n_layers": 24,
        "n_heads": 14,
        "d_model": 896,
        "d_mlp": 4864,
        "n_ctx": 32_768,
        "d_vocab": 151_936,
    },
    "gemma2": {
        "parameter_count": 2_614_341_888,
        "n_layers": 26,
        "n_heads": 8,
        "d_model": 2304,
        "d_mlp": 9216,
        "n_ctx": 8192,
        "d_vocab": 256_000,
    },
    "llama3": {
        "parameter_count": 8_030_261_248,
        "n_layers": 32,
        "n_heads": 32,
        "d_model": 4096,
        "d_mlp": 14_336,
        "n_ctx": 131_072,
        "d_vocab": 128_256,
    },
}

# Task name mappings (from mib-circuit-track/MIB_circuit_track/utils.py).
TASK_REGISTRY = {
    "ioi": "mib-bench/ioi",
    "mcqa": "mib-bench/copycolors_mcqa",
    "arithmetic_addition": "mib-bench/arithmetic_addition",
    "arithmetic_subtraction": "mib-bench/arithmetic_subtraction",
    "arc_easy": "mib-bench/arc_easy",
    "arc_challenge": "mib-bench/arc_challenge",
}

# The MIB subgraph track as its public leaderboard defines it: IOI, MCQA,
# arithmetic, and ARC, plus `interpbench_ioi`.
MIB_TASK_CONFIGS: List[Tuple[str, str]] = [
    ("interpbench", "ioi"),  # MIB's interpbench model - HAS GROUND TRUTH (AUROC)
    ("gpt2", "ioi"),
    ("qwen2.5", "ioi"),
    ("qwen2.5", "mcqa"),
    ("gemma2", "ioi"),
    ("gemma2", "mcqa"),
    ("gemma2", "arc_easy"),
    ("llama3", "ioi"),
    ("llama3", "mcqa"),
    ("llama3", "arithmetic_addition"),
    ("llama3", "arithmetic_subtraction"),
    ("llama3", "arc_easy"),
    ("llama3", "arc_challenge"),
]

# The small target set reported on, a subset of the registry above.
QUICK_MIB_TASK_CONFIGS: List[Tuple[str, str]] = [
    ("interpbench", "ioi"),
    ("gpt2", "ioi"),
    ("qwen2.5", "ioi"),
    ("qwen2.5", "mcqa"),
]


def _configure_hooked_transformer_for_attribution(model: "HookedTransformer") -> None:
    """Enable the hooks and GQA expansion required by EAP-style attribution."""
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True
    model.cfg.ungroup_grouped_query_attention = True


def _load_state_dict(
    path: str,
    *,
    map_location: str | torch.device,
) -> Mapping[str, torch.Tensor]:
    """Load a plain state dict while preferring weights-only deserialization."""
    try:
        state_dict = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location=map_location)
    if not isinstance(state_dict, Mapping):
        raise TypeError(f"Expected a state dict mapping from {path}, got {type(state_dict)!r}")
    return state_dict


@dataclass
class MIBTask:
    """One MIB benchmark task, identified as ``"{model}_{task}"``.

    The model is loaded lazily, so a freshly constructed task holds only
    identifiers.
    ``gt_graph`` is populated for the ``interpbench`` model alone, the sole MIB
    target with a ground-truth circuit.
    """

    task_id: str
    model_name: str
    task_name: str
    model: Optional["HookedTransformer"] = None
    tokenizer: Optional["PreTrainedTokenizer"] = None
    hf_model_name: str = ""
    device: str = "cpu"
    gt_graph: Optional[Any] = None  # EAP Graph for interpbench ground truth

    # Cached datasets per split
    _datasets: Dict[str, "HFEAPDataset"] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if not self.hf_model_name:
            self.hf_model_name = MODEL_REGISTRY.get(self.model_name, self.model_name)

    @property
    def has_ground_truth(self) -> bool:
        """Whether a ground-truth circuit exists, which only interpbench has."""
        return self.model_name == "interpbench"

    @property
    def n_layers(self) -> int:
        """Number of transformer layers."""
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        return self.model.cfg.n_layers

    @property
    def n_heads(self) -> int:
        """Number of attention heads per layer."""
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        return self.model.cfg.n_heads

    def load_model(
        self,
        device: Optional[str] = None,
        n_devices: int = 1,
    ) -> "HookedTransformer":
        """Load the model in place, returning immediately if it is already resident.

        The interpbench target goes through MIB's own loader and brings its
        ground-truth graph with it.
        ``n_devices`` shards the other models across TransformerLens model
        parallelism.
        """
        if self.model is not None:
            if device and str(self.model.cfg.device) != device:
                self.model = self.model.to(device)
                self.device = device
            return self.model

        device = device or self.device
        logger.info(f"Loading model {self.hf_model_name} for task {self.task_id}")

        if self.model_name == "interpbench":
            # Load interpbench model (from mib-circuit-track/run_attribution.py)
            import pickle

            from huggingface_hub import hf_hub_download
            from transformer_lens import HookedTransformer, HookedTransformerConfig
            from eap.graph import Graph as EAPGraph

            hf_cfg = hf_hub_download(
                "mib-bench/interpbench", filename="ll_model_cfg.pkl"
            )
            hf_model = hf_hub_download(
                "mib-bench/interpbench",
                subfolder="ioi_all_splits",
                filename="ll_model_100_100_80.pth",
            )

            cfg_dict = pickle.load(open(hf_cfg, "rb"))
            if isinstance(cfg_dict, dict):
                cfg = HookedTransformerConfig.from_dict(cfg_dict)
            else:
                cfg = cfg_dict
            cfg.device = device

            self.model = HookedTransformer(cfg)
            self.model.load_state_dict(_load_state_dict(hf_model, map_location=device))
            self.tokenizer = self.model.tokenizer
            _configure_hooked_transformer_for_attribution(self.model)

            # Load ground truth graph
            gt_graph_path = hf_hub_download(
                "mib-bench/interpbench", filename="interpbench_graph.json"
            )
            self.gt_graph = EAPGraph.from_json(gt_graph_path)
            logger.info(f"Loaded interpbench model with ground truth graph")
        else:
            from transformer_lens import HookedTransformer

            resolved_device = device
            if n_devices > 1 and str(device).startswith("cuda"):
                # TransformerLens expects model-parallel loads to start from the
                # primary CUDA device and spread across the next ``n_devices-1``.
                resolved_device = "cuda"

            load_kwargs = {
                "device": resolved_device,
                "n_devices": n_devices,
            }
            if self.model_name in {"qwen2.5", "gemma2", "llama3"}:
                load_kwargs["attn_implementation"] = "eager"
                load_kwargs["torch_dtype"] = torch.bfloat16

            self.model = HookedTransformer.from_pretrained(
                self.hf_model_name,
                **load_kwargs,
            )
            self.tokenizer = self.model.tokenizer
            _configure_hooked_transformer_for_attribution(self.model)

        self.device = device
        return self.model

    def get_dataset(
        self,
        split: Literal["train", "validation", "test"] = "validation",
        num_examples: Optional[int] = None,
    ) -> "HFEAPDataset":
        """Return the split's dataset, or its first ``num_examples`` rows.

        Passing ``None`` returns the whole split.
        Datasets are cached per ``(split, num_examples)``, so asking for a
        different prefix loads and keeps a second copy.
        """
        cache_key = f"{split}_{num_examples}"
        if cache_key in self._datasets:
            return self._datasets[cache_key]

        if self.tokenizer is None:
            self.load_model()

        from mi.evaluation.official_mib_api import load_official_mib_dataset_class

        dataset_class = load_official_mib_dataset_class()
        dataset = dataset_class(
            TASK_REGISTRY[self.task_name],
            self.tokenizer,
            split=split,
            task=self.task_name,
            model_name=self.model_name,
            num_examples=num_examples,
        )

        self._datasets[cache_key] = dataset
        return dataset

    def get_filtered_dataset_identity(
        self,
        split: Literal["train", "validation", "test"],
    ) -> tuple[str, int]:
        """Return the full filtered split fingerprint and count without growing the cache."""
        cache_key = f"{split}_None"
        was_cached = cache_key in self._datasets
        dataset_wrapper = self.get_dataset(split, num_examples=None)
        try:
            dataset = getattr(dataset_wrapper, "dataset", dataset_wrapper)
            fingerprint = getattr(dataset, "_fingerprint", None)
            if not isinstance(fingerprint, str) or not fingerprint.strip():
                raise RuntimeError(
                    f"Filtered {split!r} dataset for MIB task {self.task_id!r} "
                    "has no Hugging Face fingerprint."
                )
            return fingerprint, len(dataset_wrapper)
        finally:
            if (
                not was_cached
                and self._datasets.get(cache_key) is dataset_wrapper
            ):
                del self._datasets[cache_key]

    def get_dataloader(
        self,
        split: Literal["train", "validation", "test"] = "validation",
        batch_size: int = 32,
        num_examples: Optional[int] = None,
    ) -> DataLoader:
        """Return a loader over the split yielding ``(clean, corrupted, labels)``."""
        dataset = self.get_dataset(split, num_examples)
        return dataset.to_dataloader(batch_size)


def list_mib_tasks() -> Dict[str, List[str]]:
    """Return the supported task names for each MIB model."""
    result: Dict[str, List[str]] = {}
    for model, task in MIB_TASK_CONFIGS:
        if model not in result:
            result[model] = []
        result[model].append(task)
    return result


def list_mib_task_ids() -> List[str]:
    return [f"{model}_{task}" for model, task in MIB_TASK_CONFIGS]


def list_quick_mib_task_ids() -> List[str]:
    """Return the small target set used for reporting and runtime comparison.

    This subset is chosen for cheapness. The supported registry is
    ``list_mib_task_ids()``.
    """
    supported = set(list_mib_task_ids())
    task_ids = [f"{model}_{task}" for model, task in QUICK_MIB_TASK_CONFIGS]
    missing = [task_id for task_id in task_ids if task_id not in supported]
    if missing:
        raise RuntimeError(
            "Quick MIB task set contains tasks outside the supported registry: "
            f"{missing}."
        )
    return task_ids


def parse_task_id(task_id: str) -> Tuple[str, str]:
    """Split ``"{model}_{task}"`` on its first underscore.

    Raises ``ValueError`` only when there is no underscore at all: the halves
    are not checked against the registry, which :func:`load_mib_task` does.
    """
    parts = task_id.split("_", 1)
    if len(parts) != 2:
        raise ValueError(
            f"Invalid task_id format: {task_id}. Expected 'model_task' format."
        )
    return parts[0], parts[1]


def load_mib_task(
    task_id: str,
    device: str = "cpu",
    load_model: bool = True,
    n_devices: int = 1,
) -> MIBTask:
    """Build one task, raising ``ValueError`` if ``task_id`` is not registered.

    Weights are fetched only when ``load_model`` is set; otherwise the returned
    task is a handle that loads on first use.
    """
    model_name, task_name = parse_task_id(task_id)

    if (model_name, task_name) not in MIB_TASK_CONFIGS:
        valid_tasks = list_mib_task_ids()
        raise ValueError(f"Invalid MIB task: {task_id}. Valid tasks: {valid_tasks}")

    task = MIBTask(
        task_id=task_id,
        model_name=model_name,
        task_name=task_name,
        device=device,
    )

    if load_model:
        task.load_model(device, n_devices=n_devices)

    return task


def load_mib_tasks(
    task_ids: Optional[List[str]] = None,
    device: str = "cpu",
    load_models: bool = True,
    skip_errors: bool = False,
) -> List[MIBTask]:
    """Load every registered task, or only ``task_ids``.

    With ``skip_errors`` set, a task that fails to load is logged and dropped
    rather than aborting the batch, so the result can be shorter than asked
    for.
    """
    if task_ids is None:
        task_ids = list_mib_task_ids()

    tasks = []
    for task_id in task_ids:
        try:
            task = load_mib_task(task_id, device=device, load_model=load_models)
            tasks.append(task)
        except Exception as e:
            if skip_errors:
                logger.warning(f"Failed to load task {task_id}: {e}")
            else:
                raise

    return tasks


def iter_mib_tasks(
    model_filter: Optional[str] = None,
    task_filter: Optional[str] = None,
    device: str = "cpu",
) -> Iterator[MIBTask]:
    """Yield tasks matching both filters, without loading any weights."""
    for model_name, task_name in MIB_TASK_CONFIGS:
        if model_filter and model_name != model_filter:
            continue
        if task_filter and task_name != task_filter:
            continue

        task_id = f"{model_name}_{task_name}"
        yield load_mib_task(task_id, device=device, load_model=False)


def get_mib_validation_tasks() -> List[str]:
    """Return the tasks reserved for hyperparameter tuning.

    IOI has the most complete coverage across models, so the validation split
    is drawn from it.
    """
    # Use GPT-2 IOI as the primary validation task (smallest model)
    return ["gpt2_ioi"]


def get_mib_test_tasks() -> List[str]:
    """Return every task not reserved for validation."""
    validation = set(get_mib_validation_tasks())
    return [tid for tid in list_mib_task_ids() if tid not in validation]


def create_autocircuit_dataloader_from_mib(
    task: MIBTask,
    split: str = "validation",
    n_samples: int = 256,
    batch_size: int = 32,
    device: str = "cuda",
) -> "PromptDataLoader":
    """Adapt the first ``n_samples`` rows of a MIB split into a ``PromptDataLoader``.

    MIB yields raw strings paired with correct and incorrect answer indices,
    while auto-circuit needs tokenized tensors, so the prefix is tokenized in
    one batch.
    The loader carries one divergence index for the whole batch, the earliest
    position at which any pair differs; a pair whose two sides are identical
    contributes zero.
    Loads the task's model and tokenizer if they are not resident yet.
    """
    from auto_circuit.data import PromptDataset

    from .indexed_prompt_data import IndexedPromptDataLoader

    # Ensure model/tokenizer is loaded
    if task.tokenizer is None:
        task.load_model(device)

    # Get raw MIB dataset
    dataset = task.get_dataset(split, num_examples=n_samples)
    tokenizer = task.tokenizer

    # Collect data from MIB dataset
    clean_strs, corrupt_strs, labels = [], [], []
    for i in range(len(dataset)):
        clean, corrupt, label_pair = dataset[i]
        clean_strs.append(clean)
        corrupt_strs.append(corrupt)
        labels.append(label_pair)

    # Batch tokenize (efficient)
    clean_enc = tokenizer(
        clean_strs, return_tensors="pt", padding=True, add_special_tokens=False
    )
    corrupt_enc = tokenizer(
        corrupt_strs, return_tensors="pt", padding=True, add_special_tokens=False
    )

    clean_tokens = clean_enc["input_ids"].to(device)
    corrupt_tokens = corrupt_enc["input_ids"].to(device)

    # Convert labels to tensors
    # labels is list of [correct_idx, incorrect_idx] pairs
    answers = [torch.tensor([l[0]], device=device) for l in labels]
    wrong_answers = [torch.tensor([l[1]], device=device) for l in labels]

    # Create dataset
    seq_len = clean_tokens.shape[1]
    prompt_dataset = PromptDataset(
        clean_prompts=clean_tokens,
        corrupt_prompts=corrupt_tokens,
        answers=answers,
        wrong_answers=wrong_answers,
    )

    # Compute diverge_idx (where clean and corrupt first differ)
    diverge_idxs = (~(clean_tokens == corrupt_tokens)).int().argmax(dim=1)
    diverge_idx = int(diverge_idxs.min().item())

    return IndexedPromptDataLoader(
        prompt_dataset,
        seq_len=seq_len,
        diverge_idx=diverge_idx,
        batch_size=batch_size,
        shuffle=False,
    )
