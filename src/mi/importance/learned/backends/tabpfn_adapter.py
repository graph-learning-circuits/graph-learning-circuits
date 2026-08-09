"""Adapters around the upstream TabPFN per-feature transformer stack."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import importlib
import importlib.util
import math
from pathlib import Path
import sys
from threading import RLock
from types import ModuleType
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from mi.utils.memory_profile import profile_mark, profiled_stage
from mi.utils.paths import get_repo_root


_TABPFN_SUBSPACE_PREGENERATED_SEED = 42
_TABPFN_MISSING_TARGET_NAN_INDICATOR = -2.0
_TABPFN_1D_FEATURE_ATTENTION_SCORE_ELEMENT_BUDGET = 1_250_000_000
_CHECKPOINT_DEFAULT_DEVICE_LOCK = RLock()


@dataclass(frozen=True)
class _FeatureAttentionItemBatchPlan:
    configured_item_batch_limit: int | None
    item_only_batch_limit: int
    token_aware_item_batch_limit: int
    item_batch_limit: int
    attention_score_element_budget: int
    single_item_attention_score_elements: int
    single_query_attention_score_elements: int
    feature_axis_query_chunk_tokens: int
    feature_axis_query_chunk_count: int
    feature_axis_query_chunking_applied: bool
    feature_axis_key_value_chunk_tokens: int
    feature_axis_key_value_chunk_count: int
    feature_axis_key_value_chunking_applied: bool
    max_attention_score_elements_per_chunk: int


@dataclass(frozen=True)
class _FeatureAxisAttentionProjectionContext:
    x: Tensor
    w_out: Tensor
    x_shape_after_transpose: torch.Size
    compute_qkv: Any
    softmax_scale: object | None
    num_heads: int
    head_dim: int


_FeatureEmbeddingChunker = Callable[[int, int, torch.dtype, torch.device], Tensor]
_ContextFeatureEmbeddingChunker = Callable[
    [Tensor, int, int, torch.dtype, torch.device],
    Tensor,
]


def _feature_attention_score_elements(
    *,
    item_count: int,
    feature_count: int,
    num_heads: int,
) -> int:
    feature_axis_tokens = max(1, int(feature_count) + 1)
    return (
        max(1, int(item_count))
        * max(1, int(num_heads))
        * feature_axis_tokens
        * feature_axis_tokens
    )


def _feature_attention_query_chunk_score_elements(
    *,
    item_count: int,
    feature_axis_tokens: int,
    query_chunk_tokens: int,
    num_heads: int,
) -> int:
    return (
        max(1, int(item_count))
        * max(1, int(num_heads))
        * max(1, int(query_chunk_tokens))
        * max(1, int(feature_axis_tokens))
    )


def _resolve_feature_axis_query_chunk_tokens(
    *,
    item_count: int,
    feature_axis_tokens: int,
    num_heads: int,
    attention_score_element_budget: int,
) -> int:
    resolved_feature_axis_tokens = max(1, int(feature_axis_tokens))
    denominator = (
        max(1, int(item_count))
        * max(1, int(num_heads))
        * resolved_feature_axis_tokens
    )
    resolved_budget = max(1, int(attention_score_element_budget))
    if denominator > resolved_budget:
        single_query_token_denominator = max(1, int(item_count)) * max(1, int(num_heads))
        if single_query_token_denominator <= resolved_budget:
            return 1
        raise ValueError(
            "A single TabPFN 1D feature-attention query-token block requires "
            f"{single_query_token_denominator} attention score elements before "
            "key/value feature expansion, which exceeds "
            "max_feature_axis_attention_score_elements="
            f"{resolved_budget}. Reduce the item batch size, reduce the attention "
            "head count, or increase the configured attention-score budget."
        )
    return min(
        resolved_feature_axis_tokens,
        max(1, resolved_budget // denominator),
    )


def _resolve_feature_axis_key_value_chunk_tokens(
    *,
    item_count: int,
    query_chunk_tokens: int,
    feature_axis_tokens: int,
    num_heads: int,
    attention_score_element_budget: int,
) -> int:
    resolved_feature_axis_tokens = max(1, int(feature_axis_tokens))
    resolved_query_chunk_tokens = max(1, int(query_chunk_tokens))
    resolved_budget = max(1, int(attention_score_element_budget))
    denominator = (
        max(1, int(item_count))
        * max(1, int(num_heads))
        * resolved_query_chunk_tokens
    )
    if denominator > resolved_budget:
        raise ValueError(
            "A single TabPFN 1D feature-attention key/value-token block requires "
            f"{denominator} attention score elements, which exceeds "
            "max_feature_axis_attention_score_elements="
            f"{resolved_budget}. Reduce the query chunk size, item batch size, "
            "or attention head count."
        )
    budget_limited_key_tokens = max(1, resolved_budget // denominator)
    return min(
        resolved_feature_axis_tokens,
        resolved_query_chunk_tokens,
        budget_limited_key_tokens,
    )


def _feature_attention_query_key_chunk_score_elements(
    *,
    item_count: int,
    query_chunk_tokens: int,
    key_value_chunk_tokens: int,
    num_heads: int,
) -> int:
    return (
        max(1, int(item_count))
        * max(1, int(num_heads))
        * max(1, int(query_chunk_tokens))
        * max(1, int(key_value_chunk_tokens))
    )


def _resolve_1d_feature_attention_item_batch_plan(
    *,
    independent_item_count: int,
    feature_count: int,
    max_batch_size: int | None,
    num_heads: int,
    attention_score_element_budget: int | None = None,
) -> _FeatureAttentionItemBatchPlan:
    resolved_item_count = max(1, int(independent_item_count))
    resolved_score_budget = (
        int(_TABPFN_1D_FEATURE_ATTENTION_SCORE_ELEMENT_BUDGET)
        if attention_score_element_budget is None
        else max(1, int(attention_score_element_budget))
    )
    configured_item_limit = (
        None
        if max_batch_size is None
        else max(1, int(max_batch_size))
    )
    item_only_limit = (
        resolved_item_count
        if configured_item_limit is None
        else min(resolved_item_count, configured_item_limit)
    )
    feature_axis_tokens = max(1, int(feature_count) + 1)
    score_denominator = max(1, int(num_heads)) * feature_axis_tokens * feature_axis_tokens
    single_item_score_elements = score_denominator
    single_query_score_elements = max(1, int(num_heads)) * feature_axis_tokens
    single_query_key_token_score_elements = max(1, int(num_heads))
    if single_query_key_token_score_elements > resolved_score_budget:
        raise ValueError(
            "A single TabPFN 1D feature-attention query/key-token block requires "
            f"{single_query_key_token_score_elements} attention score elements, "
            "which exceeds "
            "max_feature_axis_attention_score_elements="
            f"{resolved_score_budget}. Reduce the attention head count or increase "
            "the configured attention-score budget."
        )
    if single_item_score_elements <= resolved_score_budget:
        token_aware_limit = max(1, resolved_score_budget // score_denominator)
        item_batch_limit = max(1, min(item_only_limit, token_aware_limit))
    else:
        token_aware_limit = 1
        item_batch_limit = 1
    query_chunk_tokens = _resolve_feature_axis_query_chunk_tokens(
        item_count=item_batch_limit,
        feature_axis_tokens=feature_axis_tokens,
        num_heads=num_heads,
        attention_score_element_budget=resolved_score_budget,
    )
    query_chunk_count = math.ceil(feature_axis_tokens / query_chunk_tokens)
    key_value_chunk_tokens = _resolve_feature_axis_key_value_chunk_tokens(
        item_count=item_batch_limit,
        query_chunk_tokens=query_chunk_tokens,
        feature_axis_tokens=feature_axis_tokens,
        num_heads=num_heads,
        attention_score_element_budget=resolved_score_budget,
    )
    key_value_chunk_count = math.ceil(feature_axis_tokens / key_value_chunk_tokens)
    return _FeatureAttentionItemBatchPlan(
        configured_item_batch_limit=configured_item_limit,
        item_only_batch_limit=item_only_limit,
        token_aware_item_batch_limit=token_aware_limit,
        item_batch_limit=item_batch_limit,
        attention_score_element_budget=resolved_score_budget,
        single_item_attention_score_elements=single_item_score_elements,
        single_query_attention_score_elements=single_query_score_elements,
        feature_axis_query_chunk_tokens=query_chunk_tokens,
        feature_axis_query_chunk_count=query_chunk_count,
        feature_axis_query_chunking_applied=bool(query_chunk_count > 1),
        feature_axis_key_value_chunk_tokens=key_value_chunk_tokens,
        feature_axis_key_value_chunk_count=key_value_chunk_count,
        feature_axis_key_value_chunking_applied=bool(key_value_chunk_count > 1),
        max_attention_score_elements_per_chunk=_feature_attention_query_key_chunk_score_elements(
            item_count=item_batch_limit,
            query_chunk_tokens=query_chunk_tokens,
            key_value_chunk_tokens=key_value_chunk_tokens,
            num_heads=num_heads,
        ),
    )


def tabpfn_root() -> Path:
    return get_repo_root() / "submodules" / "tabpfn"


def tabpfn_src_root() -> Path:
    return tabpfn_root() / "src"


def _install_tabpfn_import_path() -> Path:
    """Ensure the upstream TabPFN package source root is importable."""
    src_root = tabpfn_src_root()
    if not src_root.exists():
        raise FileNotFoundError(f"TabPFN source root not found: {src_root}")
    src_root_str = str(src_root)
    if src_root_str not in sys.path:
        sys.path.insert(0, src_root_str)
    return src_root


def _path_is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _module_origin_paths(module: ModuleType) -> tuple[Path, ...]:
    paths: list[Path] = []
    module_file = getattr(module, "__file__", None)
    if isinstance(module_file, str) and module_file:
        paths.append(Path(module_file))
    module_path = getattr(module, "__path__", None)
    if module_path is not None:
        for path in module_path:
            if isinstance(path, str) and path:
                paths.append(Path(path))
    return tuple(paths)


def _is_checked_out_tabpfn_module(module: ModuleType, src_root: Path) -> bool:
    shim_root = getattr(module, "_mi_tabpfn_shim_root", None)
    if shim_root == str(src_root.resolve()):
        return True
    origin_paths = _module_origin_paths(module)
    return bool(origin_paths) and all(
        path.resolve() == src_root.resolve() or _path_is_relative_to(path, src_root)
        for path in origin_paths
    )


def _reject_non_checked_out_tabpfn_modules(src_root: Path) -> None:
    conflicting_modules: list[str] = []
    for module_name, module in list(sys.modules.items()):
        if module_name != "tabpfn" and not module_name.startswith("tabpfn."):
            continue
        if not isinstance(module, ModuleType):
            conflicting_modules.append(module_name)
            continue
        if not _is_checked_out_tabpfn_module(module, src_root):
            conflicting_modules.append(module_name)
    if conflicting_modules:
        joined = ", ".join(sorted(conflicting_modules))
        raise ImportError(
            "TabPFN feature attention must use the checked-out TabPFN submodule, "
            f"but these modules were already imported from another source: {joined}. "
            "Restart the process or unload the conflicting tabpfn modules before "
            "constructing the adapter."
        )


def _install_tabpfn_package_shim() -> None:
    """Install a lightweight ``tabpfn`` package shim without executing its __init__."""
    src_root = _install_tabpfn_import_path()
    _reject_non_checked_out_tabpfn_modules(src_root)
    package_root = src_root / "tabpfn"
    if not package_root.exists():
        raise FileNotFoundError(f"TabPFN package root not found: {package_root}")
    package_paths = {
        "tabpfn": package_root,
        "tabpfn.architectures": package_root / "architectures",
        "tabpfn.architectures.base": package_root / "architectures" / "base",
        "tabpfn.architectures.shared": package_root / "architectures" / "shared",
    }
    for module_name, module_path in package_paths.items():
        if module_name in sys.modules:
            continue
        package = ModuleType(module_name)
        package.__path__ = [str(module_path)]  # type: ignore[attr-defined]
        package._mi_tabpfn_shim_root = str(src_root.resolve())  # type: ignore[attr-defined]
        sys.modules[module_name] = package
    if "tabpfn.settings" not in sys.modules:
        settings_module = ModuleType("tabpfn.settings")

        class _PytorchSettings:
            pytorch_cuda_alloc_conf = "max_split_size_mb:512"

        class _Settings:
            pytorch = _PytorchSettings()

        settings_module.settings = _Settings()
        settings_module._mi_tabpfn_shim_root = str(src_root.resolve())  # type: ignore[attr-defined]
        sys.modules["tabpfn.settings"] = settings_module


@lru_cache(maxsize=None)
def load_tabpfn_module(module_name: str) -> Any:
    """Import one module from the checked-out TabPFN submodule lazily."""
    _install_tabpfn_package_shim()
    return importlib.import_module(module_name)


@lru_cache(maxsize=1)
def load_tabpfn_per_feature_transformer_class() -> type[Any]:
    module = load_tabpfn_module("tabpfn.architectures.base.transformer")
    if not hasattr(module, "PerFeatureTransformer"):
        raise ImportError("TabPFN transformer module does not expose PerFeatureTransformer.")
    return _apply_tabpfn_learned_embedding_cuda_compatibility_patch(
        module.PerFeatureTransformer
    )


@lru_cache(maxsize=1)
def load_tabpfn_model_config_class() -> type[Any]:
    module = load_tabpfn_module("tabpfn.architectures.base.config")
    if not hasattr(module, "ModelConfig"):
        raise ImportError("TabPFN config module does not expose ModelConfig.")
    return module.ModelConfig


@lru_cache(maxsize=1)
def load_tabpfn_base_architecture_module() -> ModuleType:
    """Load the upstream base-architecture module, including its factory helpers."""
    _install_tabpfn_package_shim()
    module_name = "_mi_tabpfn_base_init"
    if module_name in sys.modules:
        existing = sys.modules[module_name]
        if not isinstance(existing, ModuleType):
            raise TypeError(f"Unexpected cached module type for {module_name!r}.")
        if hasattr(existing, "PerFeatureTransformer"):
            existing.PerFeatureTransformer = _apply_tabpfn_learned_embedding_cuda_compatibility_patch(
                existing.PerFeatureTransformer
            )
        return existing
    init_path = tabpfn_src_root() / "tabpfn" / "architectures" / "base" / "__init__.py"
    spec = importlib.util.spec_from_file_location(module_name, init_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load TabPFN base architecture module from {init_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if hasattr(module, "PerFeatureTransformer"):
        module.PerFeatureTransformer = _apply_tabpfn_learned_embedding_cuda_compatibility_patch(
            module.PerFeatureTransformer
        )
    return module


def _sample_tabpfn_learned_feature_positional_embeddings(
    transformer: Any,
    x: Tensor,
) -> Tensor:
    """Sample learned TabPFN feature embeddings on the active feature tensor device."""
    if torch.jit.is_tracing():
        positional_embedding_rng = None
    else:
        positional_embedding_rng = torch.Generator(device=x.device).manual_seed(
            transformer.random_embedding_seed
        )
    embedding_weight = transformer.feature_positional_embedding_embeddings.weight
    sampled_indices = torch.randint(
        0,
        embedding_weight.shape[0],
        (x.shape[2],),
        device=x.device,
        generator=positional_embedding_rng,
    )
    return embedding_weight[sampled_indices]


def _apply_tabpfn_learned_embedding_cuda_compatibility_patch(
    transformer_class: type[Any],
) -> type[Any]:
    """Patch learned feature-position embedding sampling onto the active tensor device."""
    existing = getattr(transformer_class, "add_embeddings", None)
    if existing is None:
        raise AttributeError(f"{transformer_class.__name__} does not define add_embeddings().")
    if getattr(existing, "_mi_learned_embedding_cuda_compatibility_patch", False):
        return transformer_class
    original_add_embeddings = existing

    def patched_add_embeddings(
        self: Any,
        x: Tensor,
        y: Tensor,
        *,
        data_dags: Any,
        num_features: int,
        seq_len: int,
        cache_embeddings: bool = False,
        use_cached_embeddings: bool = False,
    ) -> tuple[Tensor, Tensor]:
        if getattr(self, "feature_positional_embedding", None) != "learned":
            return original_add_embeddings(
                self,
                x,
                y,
                data_dags=data_dags,
                num_features=num_features,
                seq_len=seq_len,
                cache_embeddings=cache_embeddings,
                use_cached_embeddings=use_cached_embeddings,
            )
        if use_cached_embeddings and getattr(self, "cached_embeddings", None) is not None:
            return original_add_embeddings(
                self,
                x,
                y,
                data_dags=data_dags,
                num_features=num_features,
                seq_len=seq_len,
                cache_embeddings=cache_embeddings,
                use_cached_embeddings=use_cached_embeddings,
            )

        learned_embeddings = _sample_tabpfn_learned_feature_positional_embeddings(self, x)
        original_embedding_kind = self.feature_positional_embedding
        try:
            self.feature_positional_embedding = None
            x, y = original_add_embeddings(
                self,
                x + learned_embeddings[None, None],
                y,
                data_dags=data_dags,
                num_features=num_features,
                seq_len=seq_len,
                cache_embeddings=False,
                use_cached_embeddings=False,
            )
        finally:
            self.feature_positional_embedding = original_embedding_kind
        self.cached_embeddings = None
        if cache_embeddings:
            msg = "Caching embeddings is not supported with data_dags at this point."
            assert data_dags is None, msg
            self.cached_embeddings = learned_embeddings
        return x, y

    patched_add_embeddings.__doc__ = original_add_embeddings.__doc__
    patched_add_embeddings.__module__ = __name__
    patched_add_embeddings.__name__ = original_add_embeddings.__name__
    patched_add_embeddings.__qualname__ = original_add_embeddings.__qualname__
    setattr(patched_add_embeddings, "_mi_learned_embedding_cuda_compatibility_patch", True)
    setattr(patched_add_embeddings, "_mi_original_add_embeddings", original_add_embeddings)
    transformer_class.add_embeddings = patched_add_embeddings
    return transformer_class


@contextmanager
def _checkpoint_default_device(device: torch.device) -> Iterator[None]:
    """Match PyTorch checkpoint's fallback RNG device to the active feature tensor."""
    with _CHECKPOINT_DEFAULT_DEVICE_LOCK:
        previous = DefaultDeviceType.get_device_type()
        DefaultDeviceType.set_device_type(device.type)
        try:
            yield
        finally:
            DefaultDeviceType.set_device_type(previous)


def _infer_tabpfn_num_heads(input_dim: int) -> int:
    for candidate in (8, 6, 4, 3, 2, 1):
        if input_dim % candidate == 0:
            return candidate
    return 1


def _feature_position_indices(feature_ids: Tensor) -> tuple[Tensor, int]:
    flat_ids = feature_ids.reshape(-1).to(device="cpu", dtype=torch.long)
    if flat_ids.numel() == 0:
        return flat_ids, -1
    min_id = int(flat_ids.min().item())
    if min_id < 0:
        raise ValueError("TabPFN feature ids must be non-negative.")
    return flat_ids, int(flat_ids.max().item())


def _upstream_randn_rows_for_feature_ids(
    feature_ids: Tensor,
    *,
    width: int,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    flat_ids, max_id = _feature_position_indices(feature_ids)
    if max_id < 0:
        return torch.empty(*feature_ids.shape, int(width), dtype=dtype, device=device)
    rows = torch.randn(
        (max_id + 1, int(width)),
        dtype=dtype,
        device=device,
        generator=torch.Generator(device=device).manual_seed(int(seed)),
    )
    gather_indices = flat_ids.to(device=device, dtype=torch.long)
    return rows.index_select(0, gather_indices).reshape(*feature_ids.shape, int(width))


def _upstream_uniform_rows_for_feature_ids(
    feature_ids: Tensor,
    *,
    width: int,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    flat_ids, max_id = _feature_position_indices(feature_ids)
    if max_id < 0:
        return torch.empty(*feature_ids.shape, int(width), dtype=dtype, device=device)
    rows = (
        torch.rand(
            (max_id + 1, int(width)),
            dtype=dtype,
            device=device,
            generator=torch.Generator(device=device).manual_seed(int(seed)),
        )
        * 2
        - 1
    )
    gather_indices = flat_ids.to(device=device, dtype=torch.long)
    return rows.index_select(0, gather_indices).reshape(*feature_ids.shape, int(width))


def _upstream_learned_rows_for_feature_ids(
    feature_ids: Tensor,
    *,
    weight: Tensor,
    seed: int,
) -> Tensor:
    flat_ids, max_id = _feature_position_indices(feature_ids)
    if max_id < 0:
        return torch.empty(
            *feature_ids.shape,
            int(weight.shape[1]),
            dtype=weight.dtype,
            device=weight.device,
        )
    sampled_indices = torch.randint(
        0,
        int(weight.shape[0]),
        (max_id + 1,),
        dtype=torch.long,
        device=weight.device,
        generator=torch.Generator(device=weight.device).manual_seed(int(seed)),
    )
    gather_indices = sampled_indices.index_select(
        0,
        flat_ids.to(device=weight.device, dtype=torch.long),
    )
    return weight.index_select(0, gather_indices).reshape(
        *feature_ids.shape,
        int(weight.shape[1]),
    )


@dataclass(frozen=True)
class TabPFNFeatureAlignerConfig:
    """Configuration for the TabPFN feature-alignment adapter."""

    input_dim: int
    num_layers: int = 2
    num_heads: int | None = None
    features_per_group: int = 4
    feature_positional_embedding: str | None = "learned"
    max_batch_size: int | None = 128
    max_feature_axis_attention_score_elements: int = (
        _TABPFN_1D_FEATURE_ATTENTION_SCORE_ELEMENT_BUDGET
    )
    feature_embedding_seed: int = _TABPFN_SUBSPACE_PREGENERATED_SEED
    recompute_layer: bool = True
    recompute_attn: bool = False
    train_upstream: bool = False
    train_output_residual: bool = True

    def __post_init__(self) -> None:
        if int(self.input_dim) <= 0:
            raise ValueError("TabPFNFeatureAlignerConfig.input_dim must be positive.")
        if int(self.num_layers) <= 0:
            raise ValueError("TabPFNFeatureAlignerConfig.num_layers must be positive.")
        if int(self.features_per_group) <= 0:
            raise ValueError("TabPFNFeatureAlignerConfig.features_per_group must be positive.")
        if self.max_batch_size is not None and int(self.max_batch_size) <= 0:
            raise ValueError("TabPFNFeatureAlignerConfig.max_batch_size must be positive.")
        if int(self.max_feature_axis_attention_score_elements) <= 0:
            raise ValueError(
                "TabPFNFeatureAlignerConfig.max_feature_axis_attention_score_elements "
                "must be positive."
            )
        resolved_heads = (
            int(self.num_heads)
            if self.num_heads is not None
            else _infer_tabpfn_num_heads(int(self.input_dim))
        )
        if resolved_heads <= 0:
            raise ValueError("TabPFNFeatureAlignerConfig.num_heads must be positive.")
        if int(self.input_dim) % resolved_heads != 0:
            raise ValueError(
                "TabPFNFeatureAlignerConfig.input_dim must be divisible by the chosen number of heads."
            )
    @property
    def resolved_num_heads(self) -> int:
        return (
            int(self.num_heads)
            if self.num_heads is not None
            else _infer_tabpfn_num_heads(int(self.input_dim))
        )


class TabPFNFeatureAligner(nn.Module):
    """Align variable-width raw feature tokens to a fixed width with TabPFN attention."""

    def __init__(
        self,
        *,
        config: TabPFNFeatureAlignerConfig,
    ) -> None:
        super().__init__()
        self.config = config
        model_config_class = load_tabpfn_model_config_class()
        base_module = load_tabpfn_base_architecture_module()
        if not hasattr(base_module, "get_architecture"):
            raise ImportError("TabPFN base architecture module does not expose get_architecture().")
        model_config = model_config_class(
            max_num_classes=1,
            emsize=int(config.input_dim),
            features_per_group=int(config.features_per_group),
            nhead=int(config.resolved_num_heads),
            nlayers=int(config.num_layers),
            dropout=0.0,
            feature_positional_embedding=config.feature_positional_embedding,
            remove_duplicate_features=False,
            encoder_use_bias=True,
            recompute_layer=bool(config.recompute_layer),
            recompute_attn=bool(config.recompute_attn),
            encoder_type="linear",
            seed=int(config.feature_embedding_seed),
        )
        self.model = base_module.get_architecture(
            model_config,
            cache_trainset_representation=False,
        )
        if not bool(config.train_upstream):
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
            self.model.eval()
        self.output_residual = (
            nn.Linear(int(config.input_dim), int(config.input_dim))
            if bool(config.train_output_residual)
            else None
        )
        if self.output_residual is not None:
            nn.init.zeros_(self.output_residual.weight)
            nn.init.zeros_(self.output_residual.bias)

    def configure_eval_feature_attention_observation(
        self,
        *,
        enabled: bool,
    ) -> None:
        """Reset and optionally collect exact evaluation work counts."""
        if not isinstance(enabled, bool):
            raise TypeError(
                "Evaluation FeatureAttention observation control must be boolean."
            )
        self._eval_feature_attention_observation_enabled = enabled
        self._eval_feature_attention_observation = {
            "realized_chunk_count": 0,
            "realized_item_count": 0,
            "realized_bytes": 0,
        }

    def eval_feature_attention_observation_enabled(self) -> bool:
        """Return whether exact evaluation work counts are being collected."""
        return bool(
            getattr(self, "_eval_feature_attention_observation_enabled", False)
        )

    def eval_feature_attention_observation(self) -> dict[str, int]:
        """Return exact completed feature-axis chunk, item, and input-byte counts."""
        if not self.eval_feature_attention_observation_enabled():
            raise RuntimeError(
                "Evaluation FeatureAttention observation is not enabled."
            )
        payload = getattr(self, "_eval_feature_attention_observation", None)
        if not isinstance(payload, dict):
            raise RuntimeError(
                "Evaluation FeatureAttention observation state is unavailable."
            )
        return {key: int(value) for key, value in payload.items()}

    def _record_eval_feature_attention_chunk(
        self,
        *,
        item_count: int,
        input_bytes: int,
    ) -> None:
        if not self.eval_feature_attention_observation_enabled():
            return
        payload = self._eval_feature_attention_observation
        payload["realized_chunk_count"] += 1
        payload["realized_item_count"] += int(item_count)
        payload["realized_bytes"] += int(input_bytes)

    def feature_positional_embeddings_for_ids(
        self,
        feature_ids: Tensor,
        *,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return deterministic TabPFN-style feature embeddings for caller-supplied ids."""
        feature_ids = feature_ids.to(device=next(self.model.parameters()).device, dtype=torch.long)
        if feature_ids.numel() == 0:
            return torch.empty(
                *feature_ids.shape,
                int(self.config.input_dim),
                dtype=dtype,
                device=feature_ids.device,
            )
        embedding_kind = self.model.feature_positional_embedding
        seed = int(getattr(self.model, "random_embedding_seed", 42))
        if embedding_kind == "normal_rand_vec":
            return _upstream_randn_rows_for_feature_ids(
                feature_ids,
                width=int(self.config.input_dim),
                seed=seed,
                dtype=dtype,
                device=feature_ids.device,
            )
        elif embedding_kind == "uni_rand_vec":
            return _upstream_uniform_rows_for_feature_ids(
                feature_ids,
                width=int(self.config.input_dim),
                seed=seed,
                dtype=dtype,
                device=feature_ids.device,
            )
        elif embedding_kind == "learned":
            learned = self.model.feature_positional_embedding_embeddings.weight.to(
                device=feature_ids.device,
                dtype=dtype,
            )
            return _upstream_learned_rows_for_feature_ids(
                feature_ids,
                weight=learned,
                seed=seed,
            )
        elif embedding_kind == "subspace":
            subspace_dim = int(self.config.input_dim) // 4
            if subspace_dim <= 0:
                raise ValueError("TabPFN subspace feature embeddings require input_dim >= 4.")
            flat_ids, max_id = _feature_position_indices(feature_ids)
            if max_id < 0:
                return torch.empty(
                    *feature_ids.shape,
                    int(self.config.input_dim),
                    dtype=dtype,
                    device=feature_ids.device,
                )
            basis = torch.randn(
                (max_id + 1, subspace_dim),
                dtype=dtype,
                device=feature_ids.device,
                generator=torch.Generator(device=feature_ids.device).manual_seed(seed),
            )
            if subspace_dim == 48 and seed == 42:
                pregenerated = self.model.pre_generated_column_embeddings.to(
                    device=feature_ids.device,
                    dtype=dtype,
                )
                prefix_count = min(int(pregenerated.shape[0]), max_id + 1)
                if prefix_count > 0:
                    basis[:prefix_count] = pregenerated[:prefix_count]
            gather_indices = flat_ids.to(device=feature_ids.device, dtype=torch.long)
            selected_basis = basis.index_select(0, gather_indices)
            return self.model.feature_positional_embedding_embeddings(
                selected_basis.reshape(*feature_ids.shape, subspace_dim)
            )
        elif embedding_kind is None:
            return torch.zeros(
                *feature_ids.shape,
                int(self.config.input_dim),
                dtype=dtype,
                device=feature_ids.device,
            )
        else:
            raise ValueError(f"Unknown TabPFN feature_positional_embedding={embedding_kind!r}.")

    def _align_feature_matrix_chunk(self, features: Tensor) -> Tensor:
        """Run the upstream TabPFN feature aligner on one flattened feature-matrix chunk."""
        if features.ndim != 3 or features.shape[0] != 1:
            raise ValueError(
                "TabPFNFeatureAligner expects flattened features with shape [1, N, F], "
                f"got {tuple(features.shape)}."
            )
        train_and_test_features = torch.cat((features, features), dim=0)
        dummy_targets = torch.zeros(
            1,
            features.shape[1],
            dtype=features.dtype,
            device=features.device,
        )
        with _checkpoint_default_device(train_and_test_features.device):
            outputs = self.model(
                train_and_test_features,
                dummy_targets,
                only_return_standard_out=False,
            )
        if not isinstance(outputs, dict) or "test_embeddings" not in outputs:
            raise TypeError("TabPFN feature aligner expected test_embeddings in the upstream output.")
        test_embeddings = outputs["test_embeddings"]
        if test_embeddings.shape[:2] != (1, features.shape[1]):
            raise ValueError(
                "Unexpected TabPFN test-embedding shape "
                f"{tuple(test_embeddings.shape)} for input {tuple(train_and_test_features.shape)}."
            )
        return test_embeddings

    def _apply_output_residual(self, embeddings: Tensor) -> Tensor:
        output_residual = getattr(self, "output_residual", None)
        if output_residual is None:
            return embeddings
        return embeddings + output_residual(embeddings)

    def _align_feature_matrix_chunk_with_grad_policy(self, features: Tensor) -> Tensor:
        if not hasattr(self, "model"):
            return self._apply_output_residual(self._align_feature_matrix_chunk(features))
        if not bool(self.config.train_upstream):
            was_training = self.model.training
            self.model.eval()
            try:
                with torch.no_grad():
                    embeddings = self._align_feature_matrix_chunk(features)
            finally:
                self.model.train(was_training)
            return self._apply_output_residual(embeddings)
        embeddings = self._align_feature_matrix_chunk(features)
        return self._apply_output_residual(embeddings)

    def _align_feature_matrix(self, features: Tensor) -> Tensor:
        """Run the upstream TabPFN feature aligner on one flattened feature matrix.

        Upstream TabPFN interprets the middle axis of ``[1, N, F]`` as batch size.
        So large flattened prompt-pool alignments can be chunked exactly along ``N``
        without changing semantics.
        """
        if features.ndim != 3 or features.shape[0] != 1:
            raise ValueError(
                "TabPFNFeatureAligner expects flattened features with shape [1, N, F], "
                f"got {tuple(features.shape)}."
            )
        max_batch_size = self.config.max_batch_size
        if max_batch_size is None or int(features.shape[1]) <= int(max_batch_size):
            return self._align_feature_matrix_chunk_with_grad_policy(features)
        output = features.new_empty(1, int(features.shape[1]), int(self.config.input_dim))
        for chunk_start in range(0, int(features.shape[1]), int(max_batch_size)):
            chunk = features[:, chunk_start:chunk_start + int(max_batch_size), :]
            output[:, chunk_start:chunk_start + int(chunk.shape[1]), :] = (
                self._align_feature_matrix_chunk_with_grad_policy(chunk)
            )
        return output

    def _align_position_masked_feature_tensor(
        self,
        features: Tensor,
        *,
        position_mask: Tensor,
    ) -> Tensor:
        """Align a `[B, P, ..., F]` tensor while excluding masked support positions."""
        if features.ndim < 3:
            raise ValueError(
                "TabPFNFeatureAligner position-masked alignment expects shape [B, P, ..., F], "
                f"got {tuple(features.shape)}."
            )
        if position_mask.ndim != 2 or tuple(position_mask.shape) != tuple(features.shape[:2]):
            raise ValueError(
                "TabPFNFeatureAligner position_mask must match the [B, P] prefix of the features, "
                f"got mask {tuple(position_mask.shape)} for features {tuple(features.shape)}."
            )
        batch_size, num_positions = map(int, position_mask.shape)
        trailing_shape = tuple(int(dim) for dim in features.shape[2:-1])
        trailing_size = math.prod(trailing_shape) if trailing_shape else 1
        input_dim = int(features.shape[-1])
        output_dim = int(self.config.input_dim)
        resolved_mask = position_mask.to(device=features.device, dtype=torch.bool).reshape(
            batch_size * num_positions
        )
        if not bool(resolved_mask.any().item()):
            return torch.zeros(
                *features.shape[:-1],
                output_dim,
                dtype=features.dtype,
                device=features.device,
            )
        flattened_positions = features.reshape(batch_size * num_positions * trailing_size, input_dim)
        valid_position_indices = resolved_mask.nonzero(as_tuple=False).squeeze(-1)
        aligned_flat = torch.zeros(
            batch_size * num_positions * trailing_size,
            output_dim,
            dtype=features.dtype,
            device=features.device,
        )
        batch_limit = (
            None
            if self.config.max_batch_size is None
            else int(self.config.max_batch_size)
        )
        if batch_limit is None:
            batch_limit = max(1, int(valid_position_indices.numel()) * trailing_size)
        if trailing_size <= batch_limit:
            positions_per_chunk = max(1, batch_limit // trailing_size)
            trailing_offsets = torch.arange(trailing_size, device=features.device)
            for position_start in range(0, int(valid_position_indices.numel()), positions_per_chunk):
                positions = valid_position_indices[
                    position_start:position_start + positions_per_chunk
                ]
                row_indices = (
                    positions.unsqueeze(1) * trailing_size + trailing_offsets.unsqueeze(0)
                ).reshape(-1)
                aligned_chunk = self._align_feature_matrix(
                    flattened_positions.index_select(0, row_indices).reshape(1, -1, input_dim)
                ).reshape(-1, output_dim)
                aligned_flat[row_indices] = aligned_chunk
        else:
            for position in valid_position_indices:
                base = int(position.item()) * trailing_size
                for offset_start in range(0, trailing_size, batch_limit):
                    offset_stop = min(trailing_size, offset_start + batch_limit)
                    row_indices = torch.arange(
                        base + offset_start,
                        base + offset_stop,
                        device=features.device,
                    )
                    aligned_chunk = self._align_feature_matrix(
                        flattened_positions.index_select(0, row_indices).reshape(1, -1, input_dim)
                    ).reshape(-1, output_dim)
                    aligned_flat[row_indices] = aligned_chunk
        return aligned_flat.reshape(
            batch_size,
            num_positions,
            *trailing_shape,
            output_dim,
        )

    def align_feature_tensor(
        self,
        features: Tensor,
        *,
        position_mask: Tensor | None = None,
    ) -> Tensor:
        """Align one dense feature tensor with trailing raw-feature width."""
        if features.ndim < 2:
            raise ValueError(
                "TabPFNFeatureAligner.align_feature_tensor expects at least 2D input, "
                f"got {tuple(features.shape)}."
            )
        if position_mask is None:
            original_shape = tuple(features.shape[:-1])
            flattened = features.reshape(1, -1, int(features.shape[-1]))
            aligned = self._align_feature_matrix(flattened).reshape(
                *original_shape,
                int(self.config.input_dim),
            )
            return aligned
        return self._align_position_masked_feature_tensor(
            features,
            position_mask=position_mask,
        )

    @staticmethod
    def _last_projection_encoder_step(module: nn.Module) -> nn.Module:
        for child in reversed(list(module.modules())):
            out_keys = getattr(child, "out_keys", ())
            if "output" in tuple(out_keys) and hasattr(child, "_transform"):
                return child
        raise TypeError(
            f"{module.__class__.__name__} does not expose an output projection step."
        )

    @staticmethod
    def _projection_step_output(
        projection_step: nn.Module,
        state: dict[str, Tensor],
    ) -> Tensor:
        projected = projection_step(dict(state), single_eval_pos=1)
        if not isinstance(projected, dict) or "output" not in projected:
            raise TypeError(
                f"{projection_step.__class__.__name__} did not return an output tensor."
            )
        output = projected["output"]
        if not isinstance(output, Tensor):
            raise TypeError(
                f"{projection_step.__class__.__name__} returned non-tensor output."
            )
        return output

    def _feature_axis_value_embeddings(self, features: Tensor) -> Tensor:
        if int(self.config.features_per_group) != 1:
            raise ValueError("1D TabPFN feature attention requires features_per_group=1.")
        projection = self._last_projection_encoder_step(self.model.encoder)
        reference = next(projection.parameters())
        encoded_main = features.reshape(1, -1, 1).to(
            device=reference.device,
            dtype=reference.dtype,
        )
        encoded_indicators = torch.zeros_like(encoded_main)
        output = self._projection_step_output(
            projection,
            {"main": encoded_main, "nan_indicators": encoded_indicators},
        )
        expected_shape = (1, int(features.numel()), int(self.config.input_dim))
        if tuple(output.shape) != expected_shape:
            raise ValueError(
                "TabPFN feature-value projection output shape does not match the maintained "
                f"1D feature-attention contract: got={tuple(output.shape)} "
                f"expected={expected_shape}."
            )
        return output.reshape(
            int(features.shape[0]),
            int(features.shape[1]),
            int(self.config.input_dim),
        )

    def _feature_axis_summary_embedding(
        self,
        *,
        item_count: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        projection = self._last_projection_encoder_step(self.model.y_encoder)
        reference = next(projection.parameters())
        summary_main = torch.zeros(
            1,
            int(item_count),
            1,
            dtype=reference.dtype,
            device=reference.device,
        )
        summary_indicators = torch.full_like(
            summary_main,
            _TABPFN_MISSING_TARGET_NAN_INDICATOR,
        )
        output = self._projection_step_output(
            projection,
            {"main": summary_main, "nan_indicators": summary_indicators},
        )
        expected_shape = (1, int(item_count), int(self.config.input_dim))
        if tuple(output.shape) != expected_shape:
            raise ValueError(
                "TabPFN summary-token projection output shape does not match the maintained "
                f"1D feature-attention contract: got={tuple(output.shape)} "
                f"expected={expected_shape}."
            )
        summary = output.reshape(int(item_count), int(self.config.input_dim))
        return summary.to(device=device, dtype=dtype).unsqueeze(1)

    def _feature_axis_attention_query_chunk_tokens_for_state(
        self,
        state: Tensor,
    ) -> int:
        if state.ndim < 3:
            raise ValueError(
                "TabPFN feature-axis attention expects a tensor with a feature-token "
                f"axis and embedding axis, got {tuple(state.shape)}."
            )
        flat_batch_size = math.prod(int(dim) for dim in state.shape[:-2])
        feature_axis_tokens = int(state.shape[-2])
        return _resolve_feature_axis_query_chunk_tokens(
            item_count=flat_batch_size,
            feature_axis_tokens=feature_axis_tokens,
            num_heads=int(self.config.resolved_num_heads),
            attention_score_element_budget=int(
                self.config.max_feature_axis_attention_score_elements
            ),
        )

    @staticmethod
    def _require_upstream_feature_attention_attr(
        feature_attention: nn.Module,
        attr_name: str,
        *,
        layer_index: int,
    ) -> Any:
        attr = getattr(feature_attention, attr_name, None)
        if attr is None:
            raise TypeError(
                "TabPFN feature-axis attention requires the upstream "
                f"MultiHeadAttention interface on layer {layer_index}; missing "
                f"{attr_name!r}."
            )
        return attr

    def _feature_axis_attention_projection_context(
        self,
        state: Tensor,
        *,
        feature_attention: nn.Module,
        layer_index: int,
    ) -> _FeatureAxisAttentionProjectionContext:
        dropout_p = getattr(feature_attention, "dropout_p", None)
        if dropout_p not in (None, 0, 0.0):
            raise ValueError(
                "TabPFN feature-axis attention requires dropout_p=0 "
                f"on layer {layer_index}, got {dropout_p!r}."
            )
        rearrange_inputs = self._require_upstream_feature_attention_attr(
            feature_attention,
            "_rearrange_inputs_to_flat_batch",
            layer_index=layer_index,
        )
        compute_qkv = self._require_upstream_feature_attention_attr(
            feature_attention,
            "compute_qkv",
            layer_index=layer_index,
        )
        w_out = self._require_upstream_feature_attention_attr(
            feature_attention,
            "_w_out",
            layer_index=layer_index,
        )
        num_heads = self._require_upstream_feature_attention_attr(
            feature_attention,
            "_nhead",
            layer_index=layer_index,
        )
        head_dim = self._require_upstream_feature_attention_attr(
            feature_attention,
            "_d_k",
            layer_index=layer_index,
        )
        x, x_kv, x_shape_after_transpose = rearrange_inputs(state, None)
        if x_kv is not None:
            raise TypeError("TabPFN feature-axis self attention unexpectedly returned x_kv.")
        return _FeatureAxisAttentionProjectionContext(
            x=x,
            w_out=w_out,
            x_shape_after_transpose=x_shape_after_transpose,
            compute_qkv=compute_qkv,
            softmax_scale=getattr(feature_attention, "softmax_scale", None),
            num_heads=int(num_heads),
            head_dim=int(head_dim),
        )

    @staticmethod
    def _broadcast_attention_kv_to_query_heads(
        kv: Tensor,
        *,
        query_head_count: int,
    ) -> Tensor:
        key_value_head_count = int(kv.shape[-2])
        if key_value_head_count == int(query_head_count):
            return kv
        if int(query_head_count) % key_value_head_count != 0:
            raise ValueError(
                "Feature-axis attention key/value heads must divide query heads, "
                f"got query_heads={int(query_head_count)} "
                f"key_value_heads={key_value_head_count}."
            )
        share = int(query_head_count) // key_value_head_count
        return kv[..., None, :].expand(
            *([-1] * (kv.dim() - 1)),
            share,
            -1,
        ).reshape(*kv.shape[:-2], int(query_head_count), int(kv.shape[-1]))

    def _feature_axis_attention_qkv_chunk(
        self,
        context: _FeatureAxisAttentionProjectionContext,
        *,
        token_start: int,
        token_stop: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        token_start = int(token_start)
        token_stop = int(token_stop)
        if token_stop <= token_start:
            raise ValueError(
                "Feature-axis attention projection chunk must contain at least one token, "
                f"got start={token_start} stop={token_stop}."
            )
        x_chunk = context.x[:, token_start:token_stop]
        q, k, v, kv, qkv = context.compute_qkv(
            x_chunk,
            None,
            None,
            None,
            None,
            cache_kv=False,
            use_cached_kv=False,
            reuse_first_head_kv=False,
        )
        if qkv is not None:
            q_chunk, k_chunk, v_chunk = qkv.unbind(dim=-3)
        elif kv is not None:
            if q is None:
                raise TypeError("TabPFN feature attention returned KV without query projections.")
            q_chunk = q
            k_chunk, v_chunk = kv.unbind(dim=-3)
        else:
            if q is None or k is None or v is None:
                raise TypeError(
                    "TabPFN feature attention did not return complete Q/K/V projections."
                )
            q_chunk = q
            k_chunk = k
            v_chunk = v
        return q_chunk, k_chunk, v_chunk

    def _feature_axis_attention_qkv_for_state_chunk(
        self,
        state_chunk: Tensor,
        *,
        feature_attention: nn.Module,
        layer_index: int,
    ) -> tuple[_FeatureAxisAttentionProjectionContext, Tensor, Tensor, Tensor]:
        context = self._feature_axis_attention_projection_context(
            state_chunk,
            feature_attention=feature_attention,
            layer_index=layer_index,
        )
        q_chunk, k_chunk, v_chunk = self._feature_axis_attention_qkv_chunk(
            context,
            token_start=0,
            token_stop=int(context.x.shape[1]),
        )
        return context, q_chunk, k_chunk, v_chunk

    def _run_feature_axis_attention_exact_query_chunk(
        self,
        context: _FeatureAxisAttentionProjectionContext,
        *,
        query_start: int,
        query_stop: int,
        key_value_chunk_tokens: int,
    ) -> Tensor:
        q_chunk, _, _ = self._feature_axis_attention_qkv_chunk(
            context,
            token_start=query_start,
            token_stop=query_stop,
        )
        feature_axis_tokens = int(context.x.shape[1])
        query_head_count = int(q_chunk.shape[-2])
        accumulator_dtype = (
            torch.float32
            if q_chunk.dtype in {torch.float16, torch.bfloat16}
            else q_chunk.dtype
        )
        q_kernel = q_chunk.to(dtype=accumulator_dtype)
        scale = (
            float(q_kernel.shape[-1]) ** -0.5
            if context.softmax_scale is None
            else float(context.softmax_scale)
        )
        row_max = torch.full(
            q_kernel.shape[:2] + q_kernel.shape[2:3],
            -torch.inf,
            dtype=accumulator_dtype,
            device=q_kernel.device,
        )
        row_sum = torch.zeros_like(row_max)
        weighted_sum: Tensor | None = None
        for key_start in range(0, feature_axis_tokens, int(key_value_chunk_tokens)):
            key_stop = min(
                feature_axis_tokens,
                key_start + int(key_value_chunk_tokens),
            )
            _, k_chunk, v_chunk = self._feature_axis_attention_qkv_chunk(
                context,
                token_start=key_start,
                token_stop=key_stop,
            )
            k_kernel = self._broadcast_attention_kv_to_query_heads(
                k_chunk,
                query_head_count=query_head_count,
            ).to(dtype=accumulator_dtype)
            v_kernel = self._broadcast_attention_kv_to_query_heads(
                v_chunk,
                query_head_count=query_head_count,
            ).to(dtype=accumulator_dtype)
            scores = torch.einsum(
                "bqhd,bkhd->bqkh",
                q_kernel,
                k_kernel,
            )
            scores = scores * scale
            chunk_max = scores.amax(dim=2)
            next_row_max = torch.maximum(row_max, chunk_max)
            previous_scale = torch.exp(row_max - next_row_max)
            score_weights = torch.exp(scores - next_row_max.unsqueeze(2))
            row_sum = row_sum * previous_scale + score_weights.sum(dim=2)
            chunk_weighted_sum = torch.einsum(
                "bqkh,bkhd->bqhd",
                score_weights,
                v_kernel,
            )
            if weighted_sum is None:
                weighted_sum = chunk_weighted_sum
            else:
                weighted_sum = (
                    weighted_sum * previous_scale.unsqueeze(-1)
                    + chunk_weighted_sum
                )
            row_max = next_row_max
        if weighted_sum is None:
            raise RuntimeError("Feature-axis attention produced no key/value chunks.")
        row_sum = torch.where(
            row_sum > 0,
            row_sum,
            torch.full_like(row_sum, torch.finfo(row_sum.dtype).tiny),
        )
        attention_head_outputs = weighted_sum / row_sum.unsqueeze(-1)
        return torch.einsum(
            "... h d, h d s -> ... s",
            attention_head_outputs.to(dtype=context.w_out.dtype),
            context.w_out,
        )

    def _run_feature_axis_attention_exact_query_chunk_checkpointed(
        self,
        context: _FeatureAxisAttentionProjectionContext,
        *,
        query_start: int,
        query_stop: int,
        key_value_chunk_tokens: int,
    ) -> Tensor:
        def _run(x: Tensor) -> Tensor:
            return self._run_feature_axis_attention_exact_query_chunk(
                _FeatureAxisAttentionProjectionContext(
                    x=x,
                    w_out=context.w_out,
                    x_shape_after_transpose=context.x_shape_after_transpose,
                    compute_qkv=context.compute_qkv,
                    softmax_scale=context.softmax_scale,
                    num_heads=context.num_heads,
                    head_dim=context.head_dim,
                ),
                query_start=query_start,
                query_stop=query_stop,
                key_value_chunk_tokens=key_value_chunk_tokens,
            )

        if torch.cuda.is_available() and not torch.cuda.is_initialized():
            torch.cuda.current_device()
        return checkpoint(_run, context.x, use_reentrant=False)

    def _run_feature_axis_attention_query_chunked(
        self,
        state: Tensor,
        *,
        feature_attention: nn.Module,
        layer_index: int,
        query_chunk_tokens: int,
    ) -> Tensor:
        context = self._feature_axis_attention_projection_context(
            state,
            feature_attention=feature_attention,
            layer_index=layer_index,
        )
        feature_axis_tokens = int(context.x.shape[1])
        key_value_chunk_tokens = _resolve_feature_axis_key_value_chunk_tokens(
            item_count=int(context.x.shape[0]),
            query_chunk_tokens=int(query_chunk_tokens),
            feature_axis_tokens=feature_axis_tokens,
            num_heads=int(self.config.resolved_num_heads),
            attention_score_element_budget=int(
                self.config.max_feature_axis_attention_score_elements
            ),
        )
        chunk_outputs: list[Tensor] = []
        uses_attention_checkpoint = bool(
            torch.is_grad_enabled() and context.x.requires_grad
        )
        with profiled_stage(
            "tabpfn 1d feature attention query-key-chunked exact attention",
            state,
            fields={
                "layer_index": layer_index,
                "flat_batch_size": int(context.x.shape[0]),
                "feature_axis_tokens": feature_axis_tokens,
                "feature_axis_query_chunk_tokens": int(query_chunk_tokens),
                "feature_axis_query_chunk_count": math.ceil(
                    feature_axis_tokens / int(query_chunk_tokens)
                ),
                "feature_axis_key_value_chunk_tokens": int(key_value_chunk_tokens),
                "feature_axis_key_value_chunk_count": math.ceil(
                    feature_axis_tokens / int(key_value_chunk_tokens)
                ),
                "aligner_num_heads": int(self.config.resolved_num_heads),
                "uses_attention_checkpoint": uses_attention_checkpoint,
                "attention_score_element_budget": int(
                    self.config.max_feature_axis_attention_score_elements
                ),
                "max_attention_score_elements_per_chunk": (
                    _feature_attention_query_key_chunk_score_elements(
                        item_count=int(context.x.shape[0]),
                        query_chunk_tokens=int(query_chunk_tokens),
                        key_value_chunk_tokens=int(key_value_chunk_tokens),
                        num_heads=int(self.config.resolved_num_heads),
                    )
                ),
                "full_attention_score_elements_without_query_chunking": (
                    _feature_attention_score_elements(
                        item_count=int(context.x.shape[0]),
                        feature_count=feature_axis_tokens - 1,
                        num_heads=int(self.config.resolved_num_heads),
                    )
                ),
            },
        ):
            for query_start in range(0, feature_axis_tokens, int(query_chunk_tokens)):
                query_stop = min(feature_axis_tokens, query_start + int(query_chunk_tokens))
                if uses_attention_checkpoint:
                    chunk_outputs.append(
                        self._run_feature_axis_attention_exact_query_chunk_checkpointed(
                            context,
                            query_start=query_start,
                            query_stop=query_stop,
                            key_value_chunk_tokens=key_value_chunk_tokens,
                        )
                    )
                    continue
                chunk_outputs.append(
                    self._run_feature_axis_attention_exact_query_chunk(
                        context,
                        query_start=query_start,
                        query_stop=query_stop,
                        key_value_chunk_tokens=key_value_chunk_tokens,
                    )
                )
        output = torch.cat(chunk_outputs, dim=1)
        output = output.reshape(
            context.x_shape_after_transpose[:-1] + output.shape[-1:]
        )
        return state + output

    def _run_feature_axis_attention(
        self,
        state: Tensor,
        *,
        feature_attention: nn.Module,
        layer_index: int,
    ) -> Tensor:
        query_chunk_tokens = self._feature_axis_attention_query_chunk_tokens_for_state(state)
        feature_axis_tokens = int(state.shape[-2])
        if query_chunk_tokens >= feature_axis_tokens:
            return feature_attention(
                state,
                save_peak_mem_factor=None,
                add_input=True,
                allow_inplace=True,
            )
        return self._run_feature_axis_attention_query_chunked(
            state,
            feature_attention=feature_attention,
            layer_index=layer_index,
            query_chunk_tokens=query_chunk_tokens,
        )

    def _run_1d_feature_attention_layer_post_attention(
        self,
        state: Tensor,
        *,
        layer: nn.Module,
        layer_index: int,
    ) -> Tensor:
        layer_norms = getattr(layer, "layer_norms", None)
        if layer_norms is None or len(layer_norms) <= 0:
            raise ValueError(f"TabPFN layer {layer_index} does not expose feature layer norm.")
        state = layer_norms[0](
            state,
            allow_inplace=True,
            save_peak_mem_factor=None,
        )
        second_mlp = getattr(layer, "second_mlp", None)
        if second_mlp is not None:
            state = second_mlp(
                state,
                save_peak_mem_factor=None,
                add_input=True,
                allow_inplace=True,
            )
            if len(layer_norms) <= 1:
                raise ValueError(
                    f"TabPFN layer {layer_index} does not expose second-MLP layer norm."
                )
            state = layer_norms[1](
                state,
                allow_inplace=True,
                save_peak_mem_factor=None,
            )
        token_mlp = getattr(layer, "mlp", None)
        if token_mlp is None:
            raise ValueError(f"TabPFN layer {layer_index} does not expose token MLP.")
        state = token_mlp(
            state,
            save_peak_mem_factor=None,
            add_input=True,
            allow_inplace=True,
        )
        token_mlp_norm_index = 3 if second_mlp is not None else 2
        if len(layer_norms) <= token_mlp_norm_index:
            raise ValueError(f"TabPFN layer {layer_index} does not expose token-MLP layer norm.")
        state = layer_norms[token_mlp_norm_index](
            state,
            allow_inplace=True,
            save_peak_mem_factor=None,
        )
        return state

    def _run_1d_feature_attention_layer(
        self,
        state: Tensor,
        *,
        layer: nn.Module,
        layer_index: int,
    ) -> Tensor:
        feature_attention = getattr(layer, "self_attn_between_features", None)
        if feature_attention is None:
            raise ValueError(
                "TabPFN 1D feature attention requires self_attn_between_features "
                f"on layer {layer_index}."
            )
        state = self._run_feature_axis_attention(
            state,
            feature_attention=feature_attention,
            layer_index=layer_index,
        )
        return self._run_1d_feature_attention_layer_post_attention(
            state,
            layer=layer,
            layer_index=layer_index,
        )

    def _run_1d_feature_attention_layers(self, state: Tensor) -> Tensor:
        layers = getattr(self.model.transformer_encoder, "layers", None)
        if layers is None:
            raise TypeError("TabPFN transformer encoder does not expose layers.")
        for layer_index, layer in enumerate(layers):
            def _run_layer(
                x: Tensor,
                *,
                layer: nn.Module = layer,
                layer_index: int = layer_index,
            ) -> Tensor:
                return self._run_1d_feature_attention_layer(
                    x,
                    layer=layer,
                    layer_index=layer_index,
                )

            if bool(self.config.recompute_layer) and state.requires_grad:
                if torch.cuda.is_available() and not torch.cuda.is_initialized():
                    # PyTorch checkpointing requires device RNG state to exist
                    # before the checkpointed forward if CUDA is touched inside it.
                    torch.cuda.current_device()
                state = checkpoint(
                    _run_layer,
                    state,
                    use_reentrant=False,
                )
            else:
                state = _run_layer(state)
        return state

    def _feature_axis_state_token_chunk(
        self,
        features: Tensor,
        *,
        token_start: int,
        token_stop: int,
        feature_embedding_chunker: _FeatureEmbeddingChunker | None,
        state_device: torch.device,
    ) -> Tensor:
        item_count = int(features.shape[0])
        feature_count = int(features.shape[1])
        token_start = int(token_start)
        token_stop = int(token_stop)
        if not 0 <= token_start < token_stop <= feature_count + 1:
            raise ValueError(
                "Feature-token chunk must satisfy 0 <= start < stop <= F + 1, "
                f"got start={token_start} stop={token_stop} feature_count={feature_count}."
            )
        parts: list[Tensor] = []
        feature_stop = min(token_stop, feature_count)
        if token_start < feature_stop:
            feature_values = features[:, token_start:feature_stop]
            value_embeddings = self._feature_axis_value_embeddings(feature_values)
            value_embeddings = value_embeddings.to(device=state_device)
            if feature_embedding_chunker is None:
                feature_ids = torch.arange(
                    token_start,
                    feature_stop,
                    dtype=torch.long,
                    device=state_device,
                ).view(1, feature_stop - token_start).expand(
                    item_count,
                    feature_stop - token_start,
                )
                feature_embeddings = self.feature_positional_embeddings_for_ids(
                    feature_ids,
                    dtype=value_embeddings.dtype,
                )
            else:
                feature_embeddings = feature_embedding_chunker(
                    token_start,
                    feature_stop,
                    value_embeddings.dtype,
                    state_device,
                )
                expected_shape = (
                    item_count,
                    feature_stop - token_start,
                    int(self.config.input_dim),
                )
                if tuple(feature_embeddings.shape) != expected_shape:
                    raise ValueError(
                        "Feature embedding chunker must return shape [N, chunk, D], "
                        f"got {tuple(feature_embeddings.shape)} for expected "
                        f"{expected_shape}."
                    )
                feature_embeddings = feature_embeddings.to(
                    device=state_device,
                    dtype=value_embeddings.dtype,
                )
            parts.append(value_embeddings + feature_embeddings)
        if token_stop > feature_count:
            summary_dtype = (
                parts[0].dtype
                if parts
                else (
                    next(self.model.parameters()).dtype
                    if hasattr(self, "model")
                    else features.dtype
                )
            )
            parts.append(
                self._feature_axis_summary_embedding(
                    item_count=item_count,
                    dtype=summary_dtype,
                    device=state_device,
                )
            )
        if not parts:
            raise RuntimeError("Feature-token chunk construction produced no tokens.")
        return torch.cat(parts, dim=1).unsqueeze(1)

    def _run_feature_axis_attention_exact_summary_streamed(
        self,
        features: Tensor,
        *,
        feature_attention: nn.Module,
        layer_index: int,
        key_value_chunk_tokens: int,
        feature_embedding_chunker: _FeatureEmbeddingChunker | None,
        state_device: torch.device,
    ) -> Tensor:
        feature_axis_tokens = int(features.shape[1]) + 1
        summary_state = self._feature_axis_state_token_chunk(
            features,
            token_start=feature_axis_tokens - 1,
            token_stop=feature_axis_tokens,
            feature_embedding_chunker=feature_embedding_chunker,
            state_device=state_device,
        )
        summary_context, q_chunk, _, _ = self._feature_axis_attention_qkv_for_state_chunk(
            summary_state,
            feature_attention=feature_attention,
            layer_index=layer_index,
        )
        query_head_count = int(q_chunk.shape[-2])
        accumulator_dtype = (
            torch.float32
            if q_chunk.dtype in {torch.float16, torch.bfloat16}
            else q_chunk.dtype
        )
        q_kernel = q_chunk.to(dtype=accumulator_dtype)
        scale = (
            float(q_kernel.shape[-1]) ** -0.5
            if summary_context.softmax_scale is None
            else float(summary_context.softmax_scale)
        )
        row_max = torch.full(
            q_kernel.shape[:2] + q_kernel.shape[2:3],
            -torch.inf,
            dtype=accumulator_dtype,
            device=q_kernel.device,
        )
        row_sum = torch.zeros_like(row_max)
        weighted_sum: Tensor | None = None
        for key_start in range(0, feature_axis_tokens, int(key_value_chunk_tokens)):
            key_stop = min(feature_axis_tokens, key_start + int(key_value_chunk_tokens))
            key_state = self._feature_axis_state_token_chunk(
                features,
                token_start=key_start,
                token_stop=key_stop,
                feature_embedding_chunker=feature_embedding_chunker,
                state_device=state_device,
            )
            _, _, k_chunk, v_chunk = self._feature_axis_attention_qkv_for_state_chunk(
                key_state,
                feature_attention=feature_attention,
                layer_index=layer_index,
            )
            k_kernel = self._broadcast_attention_kv_to_query_heads(
                k_chunk,
                query_head_count=query_head_count,
            ).to(dtype=accumulator_dtype)
            v_kernel = self._broadcast_attention_kv_to_query_heads(
                v_chunk,
                query_head_count=query_head_count,
            ).to(dtype=accumulator_dtype)
            scores = torch.einsum("bqhd,bkhd->bqkh", q_kernel, k_kernel) * scale
            chunk_max = scores.amax(dim=2)
            next_row_max = torch.maximum(row_max, chunk_max)
            previous_scale = torch.exp(row_max - next_row_max)
            score_weights = torch.exp(scores - next_row_max.unsqueeze(2))
            row_sum = row_sum * previous_scale + score_weights.sum(dim=2)
            chunk_weighted_sum = torch.einsum("bqkh,bkhd->bqhd", score_weights, v_kernel)
            weighted_sum = (
                chunk_weighted_sum
                if weighted_sum is None
                else weighted_sum * previous_scale.unsqueeze(-1) + chunk_weighted_sum
            )
            row_max = next_row_max
        if weighted_sum is None:
            raise RuntimeError("Streamed feature-axis attention produced no key chunks.")
        row_sum = torch.where(
            row_sum > 0,
            row_sum,
            torch.full_like(row_sum, torch.finfo(row_sum.dtype).tiny),
        )
        attention_head_outputs = weighted_sum / row_sum.unsqueeze(-1)
        attention_output = torch.einsum(
            "... h d, h d s -> ... s",
            attention_head_outputs.to(dtype=summary_context.w_out.dtype),
            summary_context.w_out,
        ).to(device=summary_state.device, dtype=summary_state.dtype)
        return summary_state + attention_output.unsqueeze(1)

    def _run_1d_feature_attention_single_layer_summary_streamed(
        self,
        features: Tensor,
        *,
        feature_embedding_chunker: _FeatureEmbeddingChunker | None,
        layer: nn.Module,
        layer_index: int,
        feature_axis_query_chunk_tokens: int,
        feature_axis_key_value_chunk_tokens: int,
        state_device: torch.device,
        uses_summary_checkpoint: bool = False,
    ) -> Tensor:
        feature_attention = getattr(layer, "self_attn_between_features", None)
        if feature_attention is None:
            raise ValueError(
                "TabPFN 1D feature attention requires self_attn_between_features "
                f"on layer {layer_index}."
            )
        feature_axis_tokens = int(features.shape[1]) + 1
        fields = {
            "layer_index": layer_index,
            "flat_batch_size": int(features.shape[0]),
            "feature_axis_tokens": feature_axis_tokens,
            "feature_axis_query_chunk_tokens": int(feature_axis_query_chunk_tokens),
            "feature_axis_query_chunk_count": 1,
            "feature_axis_key_value_chunk_tokens": int(feature_axis_key_value_chunk_tokens),
            "feature_axis_key_value_chunk_count": math.ceil(
                feature_axis_tokens / int(feature_axis_key_value_chunk_tokens)
            ),
            "aligner_num_heads": int(self.config.resolved_num_heads),
            "summary_only_streaming": True,
            "uses_summary_checkpoint": bool(uses_summary_checkpoint),
            "attention_score_element_budget": int(
                self.config.max_feature_axis_attention_score_elements
            ),
        }
        with profiled_stage(
            "tabpfn 1d feature attention summary-token streamed attention",
            features,
            fields=fields,
        ):
            state = self._run_feature_axis_attention_exact_summary_streamed(
                features,
                feature_attention=feature_attention,
                layer_index=layer_index,
                key_value_chunk_tokens=feature_axis_key_value_chunk_tokens,
                feature_embedding_chunker=feature_embedding_chunker,
                state_device=state_device,
            )
            state = self._run_1d_feature_attention_layer_post_attention(
                state,
                layer=layer,
                layer_index=layer_index,
            )
        return state[:, 0, 0, :]

    def _run_1d_feature_attention_single_layer_summary_streamed_checkpointed(
        self,
        features: Tensor,
        *,
        feature_embedding_chunker: _FeatureEmbeddingChunker | None,
        layer: nn.Module,
        layer_index: int,
        feature_axis_query_chunk_tokens: int,
        feature_axis_key_value_chunk_tokens: int,
        state_device: torch.device,
    ) -> Tensor:
        def _run(x: Tensor) -> Tensor:
            return self._run_1d_feature_attention_single_layer_summary_streamed(
                x,
                feature_embedding_chunker=feature_embedding_chunker,
                layer=layer,
                layer_index=layer_index,
                feature_axis_query_chunk_tokens=feature_axis_query_chunk_tokens,
                feature_axis_key_value_chunk_tokens=feature_axis_key_value_chunk_tokens,
                state_device=state_device,
                uses_summary_checkpoint=True,
            )

        if torch.cuda.is_available() and not torch.cuda.is_initialized():
            torch.cuda.current_device()
        return checkpoint(_run, features, use_reentrant=False)

    def _align_1d_feature_attention_chunk(
        self,
        features: Tensor,
        *,
        feature_embeddings: Tensor | None = None,
        feature_embedding_chunker: _FeatureEmbeddingChunker | None = None,
        feature_embedding_requires_grad: bool = False,
    ) -> Tensor:
        """Align independent 1D feature-token sequences with TabPFN feature attention."""
        if features.ndim != 2:
            raise ValueError(
                "TabPFNFeatureAligner 1D feature attention expects [N, F] input, "
                f"got {tuple(features.shape)}."
            )
        if int(features.shape[0]) <= 0:
            raise ValueError("TabPFNFeatureAligner 1D feature attention requires N > 0.")
        item_count = int(features.shape[0])
        feature_count = int(features.shape[1])
        output_dim = int(self.config.input_dim)
        num_heads = int(self.config.resolved_num_heads)
        attention_score_element_budget = int(
            self.config.max_feature_axis_attention_score_elements
        )
        feature_axis_tokens = feature_count + 1
        feature_axis_query_chunk_tokens = _resolve_feature_axis_query_chunk_tokens(
            item_count=item_count,
            feature_axis_tokens=feature_axis_tokens,
            num_heads=num_heads,
            attention_score_element_budget=attention_score_element_budget,
        )
        feature_axis_query_chunk_count = math.ceil(
            feature_axis_tokens / feature_axis_query_chunk_tokens
        )
        feature_axis_key_value_chunk_tokens = _resolve_feature_axis_key_value_chunk_tokens(
            item_count=item_count,
            query_chunk_tokens=feature_axis_query_chunk_tokens,
            feature_axis_tokens=feature_axis_tokens,
            num_heads=num_heads,
            attention_score_element_budget=attention_score_element_budget,
        )
        feature_axis_key_value_chunk_count = math.ceil(
            feature_axis_tokens / feature_axis_key_value_chunk_tokens
        )
        state_device = (
            next(self.model.parameters()).device
            if hasattr(self, "model")
            else features.device
        )
        if feature_embeddings is not None and feature_embedding_chunker is not None:
            raise ValueError(
                "Pass either feature_embeddings or feature_embedding_chunker, not both."
            )
        if feature_embeddings is not None:
            if int(self.config.features_per_group) != 1:
                raise ValueError("Custom feature embeddings require features_per_group=1.")
            expected_embedding_shape = (item_count, feature_count, output_dim)
            if tuple(feature_embeddings.shape) != expected_embedding_shape:
                raise ValueError(
                    "feature_embeddings must have shape [N, F, D], "
                    f"got {tuple(feature_embeddings.shape)} for expected "
                    f"{expected_embedding_shape}."
                )
            def tensor_feature_embedding_chunker(
                feature_start: int,
                feature_stop: int,
                dtype: torch.dtype,
                device: torch.device,
            ) -> Tensor:
                return feature_embeddings[:, feature_start:feature_stop].to(
                    device=device,
                    dtype=dtype,
                )

            resolved_feature_embedding_chunker: _FeatureEmbeddingChunker | None = (
                tensor_feature_embedding_chunker
            )
            resolved_embedding_requires_grad = bool(feature_embeddings.requires_grad)
        else:
            resolved_feature_embedding_chunker = feature_embedding_chunker
            resolved_embedding_requires_grad = bool(feature_embedding_requires_grad)
        can_stream_single_layer_summary = (
            hasattr(self, "model")
            and int(self.config.num_layers) == 1
            and bool(
                feature_axis_query_chunk_count > 1
                or feature_axis_key_value_chunk_count > 1
                or feature_embedding_chunker is not None
            )
        )
        uses_summary_checkpoint = bool(
            can_stream_single_layer_summary
            and bool(self.config.recompute_layer)
            and torch.is_grad_enabled()
            and (
                bool(features.requires_grad)
                or bool(resolved_embedding_requires_grad)
                or bool(self.config.train_upstream)
            )
        )
        with profiled_stage(
            "tabpfn 1d feature attention model call",
            features,
            feature_embeddings,
            fields={
                "item_count": item_count,
                "feature_count": feature_count,
                "feature_axis_tokens": feature_axis_tokens,
                "uses_tabpfn_forward": False,
                "uses_item_attention": False,
                "uses_token_mlp": True,
                "output_dim": output_dim,
                "context_axis_independent": True,
                "features_per_group": int(self.config.features_per_group),
                "aligner_num_layers": int(self.config.num_layers),
                "aligner_num_heads": num_heads,
                "attention_score_elements": _feature_attention_score_elements(
                    item_count=item_count,
                    feature_count=feature_count,
                    num_heads=num_heads,
                ),
                "attention_score_elements_per_query_chunk": (
                    _feature_attention_query_chunk_score_elements(
                        item_count=item_count,
                        feature_axis_tokens=feature_axis_tokens,
                        query_chunk_tokens=feature_axis_query_chunk_tokens,
                        num_heads=num_heads,
                    )
                ),
                "attention_score_elements_per_query_key_chunk": (
                    _feature_attention_query_key_chunk_score_elements(
                        item_count=item_count,
                        query_chunk_tokens=feature_axis_query_chunk_tokens,
                        key_value_chunk_tokens=feature_axis_key_value_chunk_tokens,
                        num_heads=num_heads,
                    )
                ),
                "attention_score_element_budget": attention_score_element_budget,
                "feature_axis_query_chunk_tokens": feature_axis_query_chunk_tokens,
                "feature_axis_query_chunk_count": feature_axis_query_chunk_count,
                "feature_axis_query_chunking_applied": bool(
                    feature_axis_query_chunk_count > 1
                ),
                "feature_axis_key_value_chunk_tokens": (
                    feature_axis_key_value_chunk_tokens
                ),
                "feature_axis_key_value_chunk_count": (
                    feature_axis_key_value_chunk_count
                ),
                "feature_axis_key_value_chunking_applied": bool(
                    feature_axis_key_value_chunk_count > 1
                ),
                "feature_axis_token_state_streaming_applied": bool(
                    can_stream_single_layer_summary
                ),
                "uses_summary_checkpoint": bool(uses_summary_checkpoint),
                "has_custom_feature_embeddings": (
                    feature_embeddings is not None or feature_embedding_chunker is not None
                ),
                "train_upstream": bool(self.config.train_upstream),
                "input_requires_grad": bool(features.requires_grad),
                "embedding_requires_grad": resolved_embedding_requires_grad,
            },
        ):
            if can_stream_single_layer_summary:
                layers = getattr(self.model.transformer_encoder, "layers", None)
                if layers is None:
                    raise TypeError("TabPFN transformer encoder does not expose layers.")
                if len(layers) != 1:
                    raise ValueError(
                        "Feature-axis token-state streaming is only exact for one "
                        "TabPFN feature-attention layer because later layers require "
                        "the transformed feature-token states from earlier layers."
                    )
                summary_kwargs = {
                    "feature_embedding_chunker": resolved_feature_embedding_chunker,
                    "layer": layers[0],
                    "layer_index": 0,
                    "feature_axis_query_chunk_tokens": 1,
                    "feature_axis_key_value_chunk_tokens": feature_axis_key_value_chunk_tokens,
                    "state_device": state_device,
                }
                if uses_summary_checkpoint:
                    aligned = (
                        self._run_1d_feature_attention_single_layer_summary_streamed_checkpointed(
                            features,
                            **summary_kwargs,
                        )
                    )
                else:
                    aligned = self._run_1d_feature_attention_single_layer_summary_streamed(
                        features,
                        **summary_kwargs,
                    )
                return aligned
            value_embeddings = self._feature_axis_value_embeddings(features)
            value_embeddings = value_embeddings.to(device=state_device)
            if resolved_feature_embedding_chunker is None:
                feature_ids = torch.arange(
                    feature_count,
                    dtype=torch.long,
                    device=state_device,
                ).view(1, feature_count).expand(item_count, feature_count)
                feature_embeddings = self.feature_positional_embeddings_for_ids(
                    feature_ids,
                    dtype=value_embeddings.dtype,
                )
            else:
                feature_embeddings = resolved_feature_embedding_chunker(
                    0,
                    feature_count,
                    dtype=value_embeddings.dtype,
                    device=state_device,
                )
            value_embeddings = value_embeddings + feature_embeddings
            summary_embedding = self._feature_axis_summary_embedding(
                item_count=item_count,
                dtype=value_embeddings.dtype,
                device=state_device,
            )
            state = torch.cat((value_embeddings, summary_embedding), dim=1).unsqueeze(1)
            state = self._run_1d_feature_attention_layers(state)
            aligned = state[:, 0, -1, :]
        return aligned

    def _align_1d_feature_attention_chunk_with_grad_policy(
        self,
        features: Tensor,
        *,
        feature_embeddings: Tensor | None = None,
        feature_embedding_chunker: _FeatureEmbeddingChunker | None = None,
        feature_embedding_requires_grad: bool = False,
    ) -> Tensor:
        align_kwargs: dict[str, object] = {}
        if feature_embeddings is not None:
            align_kwargs["feature_embeddings"] = feature_embeddings
        if feature_embedding_chunker is not None:
            align_kwargs["feature_embedding_chunker"] = feature_embedding_chunker
        if feature_embedding_requires_grad:
            align_kwargs["feature_embedding_requires_grad"] = True
        if not hasattr(self, "model"):
            return self._apply_output_residual(
                self._align_1d_feature_attention_chunk(
                    features,
                    **align_kwargs,
                )
            ).to(device=features.device, dtype=features.dtype)
        if not bool(self.config.train_upstream):
            was_training = self.model.training
            self.model.eval()
            needs_input_grad = bool(features.requires_grad) or (
                feature_embeddings is not None and bool(feature_embeddings.requires_grad)
            ) or bool(feature_embedding_requires_grad)
            try:
                with torch.set_grad_enabled(needs_input_grad):
                    embeddings = self._align_1d_feature_attention_chunk(
                        features,
                        **align_kwargs,
                    )
            finally:
                self.model.train(was_training)
            return self._apply_output_residual(embeddings).to(
                device=features.device,
                dtype=features.dtype,
            )
        embeddings = self._align_1d_feature_attention_chunk(
            features,
            **align_kwargs,
        )
        return self._apply_output_residual(embeddings).to(
            device=features.device,
            dtype=features.dtype,
        )

    def align_context_feature_tensor(
        self,
        features: Tensor,
        *,
        position_mask: Tensor,
        feature_embeddings: Tensor | None = None,
        feature_embedding_chunker: _ContextFeatureEmbeddingChunker | None = None,
        feature_embedding_requires_grad: bool = False,
    ) -> Tensor:
        """Align ``[B, P, O, F]`` features independently over the feature axis.

        Each valid ``(support example, token position, graph object)`` item is a
        separate 1D sequence of feature tokens.
        The adapter calls TabPFN's feature-attention sublayers directly and does
        not run TabPFN item attention or a train/test row forward.
        """
        if features.ndim != 4:
            raise ValueError(
                "TabPFNFeatureAligner.align_context_feature_tensor expects "
                f"[B, P, O, F] input, got {tuple(features.shape)}."
            )
        if tuple(position_mask.shape) != tuple(features.shape[:2]):
            raise ValueError(
                "position_mask must match the [B, P] prefix of context features, "
                f"got mask {tuple(position_mask.shape)} for features {tuple(features.shape)}."
            )
        batch_size, num_positions, num_objects, _ = map(int, features.shape)
        output_dim = int(self.config.input_dim)
        if feature_embeddings is not None and feature_embedding_chunker is not None:
            raise ValueError(
                "Pass either feature_embeddings or feature_embedding_chunker, not both."
            )
        if feature_embeddings is not None:
            if int(self.config.features_per_group) != 1:
                raise ValueError("Custom context feature embeddings require features_per_group=1.")
            expected_embedding_shape = (num_objects, int(features.shape[-1]), output_dim)
            if tuple(feature_embeddings.shape) != expected_embedding_shape:
                raise ValueError(
                    "feature_embeddings must have shape [O, F, D], "
                    f"got {tuple(feature_embeddings.shape)} for expected {expected_embedding_shape}."
                )
            feature_embeddings = feature_embeddings.to(device=features.device, dtype=features.dtype)
            resolved_embedding_requires_grad = bool(feature_embeddings.requires_grad)
        else:
            resolved_embedding_requires_grad = bool(feature_embedding_requires_grad)
        output = torch.zeros(
            batch_size,
            num_positions,
            num_objects,
            output_dim,
            dtype=features.dtype,
            device=features.device,
        )
        resolved_mask = position_mask.to(device=features.device, dtype=torch.bool).reshape(
            batch_size * num_positions
        )
        if not bool(resolved_mask.any().item()) or num_objects == 0:
            return output
        context_features = features.reshape(batch_size * num_positions, num_objects, -1)
        valid_context_indices = resolved_mask.nonzero(as_tuple=False).squeeze(-1)
        valid_contexts = int(valid_context_indices.numel())
        feature_count = int(features.shape[-1])
        independent_item_count = valid_contexts * num_objects
        num_heads = int(self.config.resolved_num_heads)
        batch_plan = _resolve_1d_feature_attention_item_batch_plan(
            independent_item_count=independent_item_count,
            feature_count=feature_count,
            max_batch_size=self.config.max_batch_size,
            num_heads=num_heads,
            attention_score_element_budget=(
                self.config.max_feature_axis_attention_score_elements
            ),
        )
        item_batch_limit = batch_plan.item_batch_limit
        num_item_chunks = math.ceil(independent_item_count / item_batch_limit)
        if not self.eval_feature_attention_observation_enabled():
            profile_mark(
                "tabpfn feature-axis alignment plan",
                features,
                position_mask,
                feature_embeddings,
                batch_size=batch_size,
                num_positions=num_positions,
                valid_contexts=valid_contexts,
                total_contexts=batch_size * num_positions,
                num_objects=num_objects,
                feature_count=feature_count,
                output_dim=output_dim,
                independent_items=independent_item_count,
                item_batch_limit=item_batch_limit,
                configured_item_batch_limit=batch_plan.configured_item_batch_limit,
                item_only_batch_limit=batch_plan.item_only_batch_limit,
                token_aware_item_batch_limit=batch_plan.token_aware_item_batch_limit,
                token_aware_chunking_applied=bool(
                    item_batch_limit < batch_plan.item_only_batch_limit
                ),
                attention_score_element_budget=batch_plan.attention_score_element_budget,
                single_item_attention_score_elements=(
                    batch_plan.single_item_attention_score_elements
                ),
                single_query_attention_score_elements=(
                    batch_plan.single_query_attention_score_elements
                ),
                feature_axis_query_chunk_tokens=batch_plan.feature_axis_query_chunk_tokens,
                feature_axis_query_chunk_count=batch_plan.feature_axis_query_chunk_count,
                feature_axis_query_chunking_applied=(
                    batch_plan.feature_axis_query_chunking_applied
                ),
                feature_axis_key_value_chunk_tokens=(
                    batch_plan.feature_axis_key_value_chunk_tokens
                ),
                feature_axis_key_value_chunk_count=(
                    batch_plan.feature_axis_key_value_chunk_count
                ),
                feature_axis_key_value_chunking_applied=(
                    batch_plan.feature_axis_key_value_chunking_applied
                ),
                max_attention_score_elements_per_chunk=(
                    batch_plan.max_attention_score_elements_per_chunk
                ),
                num_item_chunks=num_item_chunks,
                feature_axis_tokens=feature_count + 1,
                uses_tabpfn_forward=False,
                uses_item_attention=False,
                uses_token_mlp=True,
                context_axis_independent=True,
                has_custom_feature_embeddings=(
                    feature_embeddings is not None
                    or feature_embedding_chunker is not None
                ),
                features_per_group=int(self.config.features_per_group),
                aligner_num_layers=int(self.config.num_layers),
                aligner_num_heads=num_heads,
                train_upstream=bool(self.config.train_upstream),
                input_requires_grad=bool(features.requires_grad),
                embedding_requires_grad=resolved_embedding_requires_grad,
                output_bytes=int(output.numel() * output.element_size()),
                max_feature_chunk_bytes=int(
                    item_batch_limit * feature_count * features.element_size()
                ),
                max_embedding_chunk_bytes=(
                    None
                    if feature_embeddings is None
                    and feature_embedding_chunker is None
                    else int(
                        item_batch_limit
                        * feature_count
                        * output_dim
                        * features.element_size()
                    )
                ),
            )
        output_flat = output.reshape(batch_size * num_positions, num_objects, output_dim)
        for chunk_index, item_start in enumerate(range(0, independent_item_count, item_batch_limit)):
            item_stop = min(independent_item_count, item_start + item_batch_limit)
            item_count = item_stop - item_start
            chunk_fields = {
                "chunk_index": chunk_index,
                "num_item_chunks": num_item_chunks,
                "item_start": item_start,
                "item_stop": item_stop,
                "item_count": item_count,
                "independent_items": independent_item_count,
                "num_objects": num_objects,
                "valid_contexts": valid_contexts,
                "total_contexts": batch_size * num_positions,
                "feature_count": feature_count,
                "output_dim": output_dim,
                "feature_axis_tokens": feature_count + 1,
                "uses_tabpfn_forward": False,
                "uses_item_attention": False,
                "uses_token_mlp": True,
                "item_batch_limit": item_batch_limit,
                "configured_item_batch_limit": batch_plan.configured_item_batch_limit,
                "item_only_batch_limit": batch_plan.item_only_batch_limit,
                "token_aware_item_batch_limit": batch_plan.token_aware_item_batch_limit,
                "token_aware_chunking_applied": bool(
                    item_batch_limit < batch_plan.item_only_batch_limit
                ),
                "attention_score_element_budget": batch_plan.attention_score_element_budget,
                "single_item_attention_score_elements": (
                    batch_plan.single_item_attention_score_elements
                ),
                "single_query_attention_score_elements": (
                    batch_plan.single_query_attention_score_elements
                ),
                "feature_axis_query_chunk_tokens": (
                    batch_plan.feature_axis_query_chunk_tokens
                ),
                "feature_axis_query_chunk_count": (
                    batch_plan.feature_axis_query_chunk_count
                ),
                "feature_axis_query_chunking_applied": (
                    batch_plan.feature_axis_query_chunking_applied
                ),
                "feature_axis_key_value_chunk_tokens": (
                    batch_plan.feature_axis_key_value_chunk_tokens
                ),
                "feature_axis_key_value_chunk_count": (
                    batch_plan.feature_axis_key_value_chunk_count
                ),
                "feature_axis_key_value_chunking_applied": (
                    batch_plan.feature_axis_key_value_chunking_applied
                ),
                "max_attention_score_elements_per_chunk": (
                    batch_plan.max_attention_score_elements_per_chunk
                ),
                "attention_score_elements_per_query_key_chunk": (
                    _feature_attention_query_key_chunk_score_elements(
                        item_count=item_count,
                        query_chunk_tokens=batch_plan.feature_axis_query_chunk_tokens,
                        key_value_chunk_tokens=(
                            batch_plan.feature_axis_key_value_chunk_tokens
                        ),
                        num_heads=num_heads,
                    )
                ),
                "full_key_attention_score_elements_per_query_chunk": (
                    _feature_attention_query_chunk_score_elements(
                        item_count=item_count,
                        feature_axis_tokens=feature_count + 1,
                        query_chunk_tokens=batch_plan.feature_axis_query_chunk_tokens,
                        num_heads=num_heads,
                    )
                ),
                "full_attention_score_elements_without_query_chunking": (
                    _feature_attention_score_elements(
                        item_count=item_count,
                        feature_count=feature_count,
                        num_heads=num_heads,
                    )
                ),
                "context_axis_independent": True,
                "has_custom_feature_embeddings": (
                    feature_embeddings is not None or feature_embedding_chunker is not None
                ),
                "train_upstream": bool(self.config.train_upstream),
                "input_requires_grad": bool(features.requires_grad),
                "embedding_requires_grad": (
                    resolved_embedding_requires_grad
                ),
                "feature_chunk_bytes": int(
                    item_count * feature_count * features.element_size()
                ),
                "embedding_chunk_bytes": (
                    None
                    if feature_embeddings is None and feature_embedding_chunker is None
                    else int(
                        item_count
                        * feature_count
                        * output_dim
                        * features.element_size()
                    )
                ),
            }
            with profiled_stage(
                "tabpfn feature-axis alignment prepare item chunk",
                features,
                feature_embeddings,
                fields=chunk_fields,
            ):
                item_indices = torch.arange(
                    item_start,
                    item_stop,
                    dtype=torch.long,
                    device=features.device,
                )
                context_offsets = torch.div(item_indices, num_objects, rounding_mode="floor")
                object_indices = item_indices.remainder(num_objects)
                flat_context_indices = valid_context_indices.index_select(0, context_offsets)
                feature_embedding_chunk = (
                    None
                    if feature_embeddings is None
                    else feature_embeddings.index_select(0, object_indices)
                )
                local_feature_embedding_chunker: _FeatureEmbeddingChunker | None = None
                if feature_embedding_chunker is not None:
                    selected_object_indices = object_indices.detach().clone()

                    def local_feature_embedding_chunker(
                        feature_start: int,
                        feature_stop: int,
                        dtype: torch.dtype,
                        device: torch.device,
                        *,
                        selected_object_indices: Tensor = selected_object_indices,
                    ) -> Tensor:
                        return feature_embedding_chunker(
                            selected_object_indices,
                            feature_start,
                            feature_stop,
                            dtype,
                            device,
                        )

                feature_chunk = context_features[flat_context_indices, object_indices]
                if feature_chunk.numel() and not bool(torch.isfinite(feature_chunk).all().item()):
                    raise ValueError("TabPFNFeatureAligner received non-finite raw feature values.")
            with profiled_stage(
                "tabpfn feature-axis alignment item chunk",
                feature_chunk,
                feature_embedding_chunk,
                fields=chunk_fields,
            ):
                if feature_embedding_chunk is None:
                    if local_feature_embedding_chunker is None and not resolved_embedding_requires_grad:
                        aligned_chunk = (
                            self._align_1d_feature_attention_chunk_with_grad_policy(
                                feature_chunk
                            )
                        )
                    else:
                        aligned_chunk = (
                            self._align_1d_feature_attention_chunk_with_grad_policy(
                                feature_chunk,
                                feature_embedding_chunker=local_feature_embedding_chunker,
                                feature_embedding_requires_grad=resolved_embedding_requires_grad,
                            )
                        )
                else:
                    aligned_chunk = (
                        self._align_1d_feature_attention_chunk_with_grad_policy(
                            feature_chunk,
                            feature_embeddings=feature_embedding_chunk,
                        )
                    )
                output_flat[flat_context_indices, object_indices] = aligned_chunk
            self._record_eval_feature_attention_chunk(
                item_count=item_count,
                input_bytes=(
                    item_count * feature_count * features.element_size()
                ),
            )
        return output


__all__ = [
    "TabPFNFeatureAligner",
    "TabPFNFeatureAlignerConfig",
    "load_tabpfn_base_architecture_module",
    "load_tabpfn_model_config_class",
    "load_tabpfn_module",
    "load_tabpfn_per_feature_transformer_class",
    "tabpfn_root",
    "tabpfn_src_root",
]
