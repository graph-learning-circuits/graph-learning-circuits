"""Encode variable-length feature vectors with the feature attention layers of TabPFN."""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from mi.utils.paths import get_repo_root

_TABPFN_SUBSPACE_PREGENERATED_SEED = 42
_TABPFN_MISSING_TARGET_NAN_INDICATOR = -2.0
_TABPFN_1D_FEATURE_ATTENTION_SCORE_ELEMENT_BUDGET = 1_250_000_000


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


_FeatureEmbeddingChunker = Callable[[int, int, torch.dtype, torch.device], Tensor]
_ContextFeatureEmbeddingChunker = Callable[
    [Tensor, int, int, torch.dtype, torch.device],
    Tensor,
]


def _resolve_feature_axis_query_chunk_tokens(
    *,
    item_count: int,
    feature_axis_tokens: int,
    num_heads: int,
    attention_score_element_budget: int,
) -> int:
    resolved_feature_axis_tokens = max(1, int(feature_axis_tokens))
    denominator = (
        max(1, int(item_count)) * max(1, int(num_heads)) * resolved_feature_axis_tokens
    )
    resolved_budget = max(1, int(attention_score_element_budget))
    if denominator > resolved_budget:
        single_query_token_denominator = max(1, int(item_count)) * max(
            1, int(num_heads)
        )
        if single_query_token_denominator <= resolved_budget:
            return 1
        raise ValueError(
            "One query token block of TabPFN 1D feature attention requires "
            f"{single_query_token_denominator} attention score elements before "
            "the key and value expansion, which exceeds "
            "max_feature_axis_attention_score_elements="
            f"{resolved_budget}. Reduce the item batch size or the number of "
            "attention heads, or increase max_feature_axis_attention_score_elements."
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
        max(1, int(item_count)) * max(1, int(num_heads)) * resolved_query_chunk_tokens
    )
    if denominator > resolved_budget:
        raise ValueError(
            "One key and value token block of TabPFN 1D feature attention requires "
            f"{denominator} attention score elements, which exceeds "
            "max_feature_axis_attention_score_elements="
            f"{resolved_budget}. Reduce the query chunk size, the item batch size, "
            "or the number of attention heads."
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
        None if max_batch_size is None else max(1, int(max_batch_size))
    )
    item_only_limit = (
        resolved_item_count
        if configured_item_limit is None
        else min(resolved_item_count, configured_item_limit)
    )
    feature_axis_tokens = max(1, int(feature_count) + 1)
    score_denominator = (
        max(1, int(num_heads)) * feature_axis_tokens * feature_axis_tokens
    )
    single_item_score_elements = score_denominator
    single_query_score_elements = max(1, int(num_heads)) * feature_axis_tokens
    single_query_key_token_score_elements = max(1, int(num_heads))
    if single_query_key_token_score_elements > resolved_score_budget:
        raise ValueError(
            "One query and key token block of TabPFN 1D feature attention requires "
            f"{single_query_key_token_score_elements} attention score elements, "
            "which exceeds "
            "max_feature_axis_attention_score_elements="
            f"{resolved_score_budget}. Reduce the number of attention heads or "
            "increase max_feature_axis_attention_score_elements."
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
    """Add the TabPFN source directory to ``sys.path`` and return it."""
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
    """Register empty ``tabpfn`` packages so that submodules import without running ``tabpfn/__init__.py``."""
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


@cache
def load_tabpfn_module(module_name: str) -> Any:
    """Import and cache one module from the TabPFN submodule."""
    _install_tabpfn_package_shim()
    return importlib.import_module(module_name)


@lru_cache(maxsize=1)
def load_tabpfn_model_config_class() -> type[Any]:
    module = load_tabpfn_module("tabpfn.architectures.base.config")
    if not hasattr(module, "ModelConfig"):
        raise ImportError("TabPFN config module does not expose ModelConfig.")
    return module.ModelConfig


@lru_cache(maxsize=1)
def load_tabpfn_base_architecture_module() -> ModuleType:
    """Load the TabPFN ``architectures.base`` package, which provides ``get_architecture``."""
    _install_tabpfn_package_shim()
    module_name = "_mi_tabpfn_base_init"
    if module_name in sys.modules:
        return sys.modules[module_name]
    init_path = tabpfn_src_root() / "tabpfn" / "architectures" / "base" / "__init__.py"
    spec = importlib.util.spec_from_file_location(module_name, init_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load TabPFN base architecture from {init_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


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


@dataclass(frozen=True)
class FeatureAttentionConfig:
    """Settings for TabPFN feature attention."""

    output_dim: int
    num_layers: int = 1
    num_heads: int | None = None
    features_per_group: int = 1
    feature_positional_embedding: str = "subspace"
    max_batch_size: int | None = 8
    max_feature_axis_attention_score_elements: int = (
        _TABPFN_1D_FEATURE_ATTENTION_SCORE_ELEMENT_BUDGET
    )
    train_upstream: bool = True

    def __post_init__(self) -> None:
        if int(self.output_dim) <= 0:
            raise ValueError("FeatureAttentionConfig.output_dim must be positive.")
        if int(self.num_layers) <= 0:
            raise ValueError("FeatureAttentionConfig.num_layers must be positive.")
        if int(self.features_per_group) != 1:
            raise ValueError(
                "FeatureAttentionConfig.features_per_group must be 1, so that each "
                "scalar coordinate is one TabPFN feature token."
            )
        if self.max_batch_size is not None and int(self.max_batch_size) <= 0:
            raise ValueError("FeatureAttentionConfig.max_batch_size must be positive.")
        if int(self.max_feature_axis_attention_score_elements) <= 0:
            raise ValueError(
                "FeatureAttentionConfig.max_feature_axis_attention_score_elements "
                "must be positive."
            )
        if self.num_heads is not None:
            if int(self.num_heads) <= 0:
                raise ValueError("FeatureAttentionConfig.num_heads must be positive.")
            if int(self.output_dim) % int(self.num_heads) != 0:
                raise ValueError(
                    "FeatureAttentionConfig.output_dim must be divisible by num_heads."
                )
        if self.feature_positional_embedding != "subspace":
            raise ValueError(
                "FeatureAttentionConfig.feature_positional_embedding="
                f"{self.feature_positional_embedding!r} is not supported. "
                "Use 'subspace'."
            )

        if self.train_upstream is not True:
            raise ValueError("FeatureAttentionConfig.train_upstream must be True.")

    @property
    def resolved_num_heads(self) -> int:
        return (
            int(self.num_heads)
            if self.num_heads is not None
            else _infer_tabpfn_num_heads(int(self.output_dim))
        )


class TabPFNFeatureAligner(nn.Module):
    """Encode variable-length raw feature vectors as fixed-width vectors with TabPFN feature attention."""

    def __init__(
        self,
        *,
        config: FeatureAttentionConfig,
    ) -> None:
        super().__init__()
        self.config = config
        model_config_class = load_tabpfn_model_config_class()
        base_module = load_tabpfn_base_architecture_module()
        if not hasattr(base_module, "get_architecture"):
            raise ImportError(
                "TabPFN base architecture module does not expose get_architecture()."
            )
        model_config = model_config_class(
            max_num_classes=1,
            emsize=int(config.output_dim),
            features_per_group=1,
            nhead=int(config.resolved_num_heads),
            nlayers=int(config.num_layers),
            dropout=0.0,
            feature_positional_embedding="subspace",
            remove_duplicate_features=False,
            encoder_use_bias=True,
            recompute_layer=True,
            recompute_attn=False,
            encoder_type="linear",
            seed=_TABPFN_SUBSPACE_PREGENERATED_SEED,
        )
        self.model = base_module.get_architecture(
            model_config,
            cache_trainset_representation=False,
        )

    def feature_positional_embeddings_for_ids(
        self,
        feature_ids: Tensor,
        *,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return the TabPFN subspace positional embeddings for ``feature_ids``."""
        feature_ids = feature_ids.to(
            device=next(self.model.parameters()).device, dtype=torch.long
        )
        if feature_ids.numel() == 0:
            return torch.empty(
                *feature_ids.shape,
                int(self.config.output_dim),
                dtype=dtype,
                device=feature_ids.device,
            )
        seed = int(getattr(self.model, "random_embedding_seed", 42))
        subspace_dim = int(self.config.output_dim) // 4
        if subspace_dim <= 0:
            raise ValueError(
                "TabPFN subspace feature embeddings require output_dim >= 4."
            )
        flat_ids, max_id = _feature_position_indices(feature_ids)
        if max_id < 0:
            return torch.empty(
                *feature_ids.shape,
                int(self.config.output_dim),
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
        expected_shape = (1, int(features.numel()), int(self.config.output_dim))
        if tuple(output.shape) != expected_shape:
            raise ValueError(
                "TabPFN feature value projection returned an unexpected shape: "
                f"got={tuple(output.shape)} expected={expected_shape}."
            )
        return output.reshape(
            int(features.shape[0]),
            int(features.shape[1]),
            int(self.config.output_dim),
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
        expected_shape = (1, int(item_count), int(self.config.output_dim))
        if tuple(output.shape) != expected_shape:
            raise ValueError(
                "TabPFN summary token projection returned an unexpected shape: "
                f"got={tuple(output.shape)} expected={expected_shape}."
            )
        summary = output.reshape(int(item_count), int(self.config.output_dim))
        return summary.to(device=device, dtype=dtype).unsqueeze(1)

    def _feature_axis_attention_query_chunk_tokens_for_state(
        self,
        state: Tensor,
    ) -> int:
        if state.ndim < 3:
            raise ValueError(
                "TabPFN feature axis attention expects a tensor with a feature token "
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
                "TabPFN feature axis attention requires the TabPFN "
                f"MultiHeadAttention interface on layer {layer_index}, which lacks "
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
                "TabPFN feature axis attention requires dropout_p=0 "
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
        x, x_kv, x_shape_after_transpose = rearrange_inputs(state, None)
        if x_kv is not None:
            raise TypeError(
                "TabPFN feature axis self attention unexpectedly returned x_kv."
            )
        return _FeatureAxisAttentionProjectionContext(
            x=x,
            w_out=w_out,
            x_shape_after_transpose=x_shape_after_transpose,
            compute_qkv=compute_qkv,
            softmax_scale=getattr(feature_attention, "softmax_scale", None),
        )

    @staticmethod
    def _broadcast_attention_kv_to_query_heads(
        kv: Tensor,
        *,
        query_head_count: int,
    ) -> Tensor:
        key_value_head_count = int(kv.shape[-2])
        if int(query_head_count) % key_value_head_count != 0:
            raise ValueError(
                "The number of key and value heads must divide the number of query heads."
            )
        attention = load_tabpfn_module(
            "tabpfn.architectures.base.attention.full_attention"
        )
        return attention.MultiHeadAttention.broadcast_kv_across_heads(
            kv, int(query_head_count) // key_value_head_count
        )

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
                "Feature axis attention projection chunk must contain at least one token, "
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
                raise TypeError(
                    "TabPFN feature attention returned key and value projections without query projections."
                )
            q_chunk = q
            k_chunk, v_chunk = kv.unbind(dim=-3)
        else:
            if q is None or k is None or v is None:
                raise TypeError(
                    "TabPFN feature attention did not return complete query, key, and value projections."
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

    def _stream_attention(
        self,
        q_chunk: Tensor,
        key_value_chunks: Iterable[tuple[Tensor, Tensor]],
        *,
        softmax_scale: object | None,
        w_out: Tensor,
    ) -> Tensor:
        """Compute exact softmax attention over chunks of keys and values with an online softmax."""
        query_head_count = int(q_chunk.shape[-2])
        accumulator_dtype = (
            torch.float32
            if q_chunk.dtype in {torch.float16, torch.bfloat16}
            else q_chunk.dtype
        )
        q_kernel = q_chunk.to(dtype=accumulator_dtype)
        scale = (
            float(q_kernel.shape[-1]) ** -0.5
            if softmax_scale is None
            else float(softmax_scale)
        )
        row_max = torch.full(
            q_kernel.shape[:2] + q_kernel.shape[2:3],
            -torch.inf,
            dtype=accumulator_dtype,
            device=q_kernel.device,
        )
        row_sum = torch.zeros_like(row_max)
        weighted_sum: Tensor | None = None
        for k_chunk, v_chunk in key_value_chunks:
            k_kernel = self._broadcast_attention_kv_to_query_heads(
                k_chunk, query_head_count=query_head_count
            ).to(dtype=accumulator_dtype)
            v_kernel = self._broadcast_attention_kv_to_query_heads(
                v_chunk, query_head_count=query_head_count
            ).to(dtype=accumulator_dtype)
            scores = torch.einsum("bqhd,bkhd->bqkh", q_kernel, k_kernel) * scale
            chunk_max = scores.amax(dim=2)
            next_row_max = torch.maximum(row_max, chunk_max)
            previous_scale = torch.exp(row_max - next_row_max)
            score_weights = torch.exp(scores - next_row_max.unsqueeze(2))
            row_sum = row_sum * previous_scale + score_weights.sum(dim=2)
            chunk_weighted_sum = torch.einsum(
                "bqkh,bkhd->bqhd", score_weights, v_kernel
            )
            weighted_sum = (
                chunk_weighted_sum
                if weighted_sum is None
                else weighted_sum * previous_scale.unsqueeze(-1) + chunk_weighted_sum
            )
            row_max = next_row_max
        if weighted_sum is None:
            raise RuntimeError(
                "Feature axis attention produced no key and value chunks."
            )
        row_sum = torch.where(
            row_sum > 0,
            row_sum,
            torch.full_like(row_sum, torch.finfo(row_sum.dtype).tiny),
        )
        attention_head_outputs = weighted_sum / row_sum.unsqueeze(-1)
        return torch.einsum(
            "... h d, h d s -> ... s",
            attention_head_outputs.to(dtype=w_out.dtype),
            w_out,
        )

    def _run_feature_axis_attention_exact_query_chunk(
        self,
        context: _FeatureAxisAttentionProjectionContext,
        *,
        query_start: int,
        query_stop: int,
        key_value_chunk_tokens: int,
    ) -> Tensor:
        q_chunk, _, _ = self._feature_axis_attention_qkv_chunk(
            context, token_start=query_start, token_stop=query_stop
        )
        feature_axis_tokens = int(context.x.shape[1])

        def key_values():
            for start in range(0, feature_axis_tokens, int(key_value_chunk_tokens)):
                _, k_chunk, v_chunk = self._feature_axis_attention_qkv_chunk(
                    context,
                    token_start=start,
                    token_stop=min(
                        feature_axis_tokens, start + int(key_value_chunk_tokens)
                    ),
                )
                yield k_chunk, v_chunk

        return self._stream_attention(
            q_chunk,
            key_values(),
            softmax_scale=context.softmax_scale,
            w_out=context.w_out,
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
        query_chunk_tokens = self._feature_axis_attention_query_chunk_tokens_for_state(
            state
        )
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
            raise ValueError(
                f"TabPFN layer {layer_index} does not expose the feature layer norm."
            )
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
                    f"TabPFN layer {layer_index} does not expose the layer norm of its second MLP."
                )
            state = layer_norms[1](
                state,
                allow_inplace=True,
                save_peak_mem_factor=None,
            )
        token_mlp = getattr(layer, "mlp", None)
        if token_mlp is None:
            raise ValueError(
                f"TabPFN layer {layer_index} does not expose the token MLP."
            )
        state = token_mlp(
            state,
            save_peak_mem_factor=None,
            add_input=True,
            allow_inplace=True,
        )
        token_mlp_norm_index = 3 if second_mlp is not None else 2
        if len(layer_norms) <= token_mlp_norm_index:
            raise ValueError(
                f"TabPFN layer {layer_index} does not expose the layer norm of the token MLP."
            )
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

            if state.requires_grad:
                if torch.cuda.is_available() and not torch.cuda.is_initialized():
                    # PyTorch checkpointing requires the CUDA RNG state to exist before a
                    # checkpointed forward pass that uses CUDA.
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
                "Feature token chunk must satisfy 0 <= start < stop <= F + 1, "
                f"got start={token_start} stop={token_stop} feature_count={feature_count}."
            )
        parts: list[Tensor] = []
        feature_stop = min(token_stop, feature_count)
        if token_start < feature_stop:
            feature_values = features[:, token_start:feature_stop]
            value_embeddings = self._feature_axis_value_embeddings(feature_values)
            value_embeddings = value_embeddings.to(device=state_device)
            if feature_embedding_chunker is None:
                feature_ids = (
                    torch.arange(
                        token_start,
                        feature_stop,
                        dtype=torch.long,
                        device=state_device,
                    )
                    .view(1, feature_stop - token_start)
                    .expand(
                        item_count,
                        feature_stop - token_start,
                    )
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
                    int(self.config.output_dim),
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
                parts[0].dtype if parts else (next(self.model.parameters()).dtype)
            )
            parts.append(
                self._feature_axis_summary_embedding(
                    item_count=item_count,
                    dtype=summary_dtype,
                    device=state_device,
                )
            )
        if not parts:
            raise RuntimeError("Feature token chunk construction produced no tokens.")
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
        context, q_chunk, _, _ = self._feature_axis_attention_qkv_for_state_chunk(
            summary_state, feature_attention=feature_attention, layer_index=layer_index
        )

        def key_values():
            for start in range(0, feature_axis_tokens, int(key_value_chunk_tokens)):
                key_state = self._feature_axis_state_token_chunk(
                    features,
                    token_start=start,
                    token_stop=min(
                        feature_axis_tokens, start + int(key_value_chunk_tokens)
                    ),
                    feature_embedding_chunker=feature_embedding_chunker,
                    state_device=state_device,
                )
                _, _, k_chunk, v_chunk = (
                    self._feature_axis_attention_qkv_for_state_chunk(
                        key_state,
                        feature_attention=feature_attention,
                        layer_index=layer_index,
                    )
                )
                yield k_chunk, v_chunk

        output = self._stream_attention(
            q_chunk,
            key_values(),
            softmax_scale=context.softmax_scale,
            w_out=context.w_out,
        ).to(device=summary_state.device, dtype=summary_state.dtype)
        return summary_state + output.unsqueeze(1)

    def _run_1d_feature_attention_single_layer_summary_streamed(
        self,
        features: Tensor,
        *,
        feature_embedding_chunker: _FeatureEmbeddingChunker | None,
        layer: nn.Module,
        layer_index: int,
        feature_axis_key_value_chunk_tokens: int,
        state_device: torch.device,
    ) -> Tensor:
        feature_attention = getattr(layer, "self_attn_between_features", None)
        if feature_attention is None:
            raise ValueError(
                "TabPFN 1D feature attention requires self_attn_between_features "
                f"on layer {layer_index}."
            )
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
        feature_axis_key_value_chunk_tokens: int,
        state_device: torch.device,
    ) -> Tensor:
        def _run(x: Tensor) -> Tensor:
            return self._run_1d_feature_attention_single_layer_summary_streamed(
                x,
                feature_embedding_chunker=feature_embedding_chunker,
                layer=layer,
                layer_index=layer_index,
                feature_axis_key_value_chunk_tokens=feature_axis_key_value_chunk_tokens,
                state_device=state_device,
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
    ) -> Tensor:
        """Return the summary token state after TabPFN feature attention for each row of ``features``."""
        if features.ndim != 2:
            raise ValueError(
                "TabPFNFeatureAligner 1D feature attention expects [N, F] input, "
                f"got {tuple(features.shape)}."
            )
        if int(features.shape[0]) <= 0:
            raise ValueError(
                "TabPFNFeatureAligner 1D feature attention requires N > 0."
            )
        item_count = int(features.shape[0])
        feature_count = int(features.shape[1])
        output_dim = int(self.config.output_dim)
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
        feature_axis_key_value_chunk_tokens = (
            _resolve_feature_axis_key_value_chunk_tokens(
                item_count=item_count,
                query_chunk_tokens=feature_axis_query_chunk_tokens,
                feature_axis_tokens=feature_axis_tokens,
                num_heads=num_heads,
                attention_score_element_budget=attention_score_element_budget,
            )
        )
        feature_axis_key_value_chunk_count = math.ceil(
            feature_axis_tokens / feature_axis_key_value_chunk_tokens
        )
        state_device = next(self.model.parameters()).device
        if feature_embeddings is not None and feature_embedding_chunker is not None:
            raise ValueError(
                "Pass either feature_embeddings or feature_embedding_chunker, not both."
            )
        if feature_embeddings is not None:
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
        else:
            resolved_feature_embedding_chunker = feature_embedding_chunker
        can_stream_single_layer_summary = int(self.config.num_layers) == 1 and bool(
            feature_axis_query_chunk_count > 1
            or feature_axis_key_value_chunk_count > 1
            or feature_embedding_chunker is not None
        )
        uses_summary_checkpoint = (
            can_stream_single_layer_summary and torch.is_grad_enabled()
        )
        if can_stream_single_layer_summary:
            layers = getattr(self.model.transformer_encoder, "layers", None)
            if layers is None:
                raise TypeError("TabPFN transformer encoder does not expose layers.")
            if len(layers) != 1:
                raise ValueError(
                    "Streaming feature token states is exact only for one TabPFN feature "
                    "attention layer, because later layers need the transformed feature "
                    "token states of earlier layers."
                )
            summary_kwargs = {
                "feature_embedding_chunker": resolved_feature_embedding_chunker,
                "layer": layers[0],
                "layer_index": 0,
                "feature_axis_key_value_chunk_tokens": feature_axis_key_value_chunk_tokens,
                "state_device": state_device,
            }
            if uses_summary_checkpoint:
                aligned = self._run_1d_feature_attention_single_layer_summary_streamed_checkpointed(
                    features,
                    **summary_kwargs,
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
            feature_ids = (
                torch.arange(
                    feature_count,
                    dtype=torch.long,
                    device=state_device,
                )
                .view(1, feature_count)
                .expand(item_count, feature_count)
            )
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

    def align_context_feature_tensor(
        self,
        features: Tensor,
        *,
        position_mask: Tensor,
        feature_embeddings: Tensor | None = None,
        feature_embedding_chunker: _ContextFeatureEmbeddingChunker | None = None,
    ) -> Tensor:
        """Encode a ``[B, P, O, F]`` tensor along its feature axis into a ``[B, P, O, D]`` tensor.

        Each graph object at each valid example and position gives one sequence of ``F`` feature tokens.
        Only the feature attention sublayers of TabPFN run.
        Entries at positions where ``position_mask`` is False are zero.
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
        output_dim = int(self.config.output_dim)
        if feature_embeddings is not None and feature_embedding_chunker is not None:
            raise ValueError(
                "Pass either feature_embeddings or feature_embedding_chunker, not both."
            )
        if feature_embeddings is not None:
            expected_embedding_shape = (
                num_objects,
                int(features.shape[-1]),
                output_dim,
            )
            if tuple(feature_embeddings.shape) != expected_embedding_shape:
                raise ValueError(
                    "feature_embeddings must have shape [O, F, D], "
                    f"got {tuple(feature_embeddings.shape)} for expected {expected_embedding_shape}."
                )
            feature_embeddings = feature_embeddings.to(
                device=features.device, dtype=features.dtype
            )
        output = torch.zeros(
            batch_size,
            num_positions,
            num_objects,
            output_dim,
            dtype=features.dtype,
            device=features.device,
        )
        resolved_mask = position_mask.to(
            device=features.device, dtype=torch.bool
        ).reshape(batch_size * num_positions)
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
        output_flat = output.reshape(
            batch_size * num_positions, num_objects, output_dim
        )
        for item_start in range(0, independent_item_count, item_batch_limit):
            item_stop = min(independent_item_count, item_start + item_batch_limit)
            item_indices = torch.arange(
                item_start,
                item_stop,
                dtype=torch.long,
                device=features.device,
            )
            context_offsets = torch.div(
                item_indices, num_objects, rounding_mode="floor"
            )
            object_indices = item_indices.remainder(num_objects)
            flat_context_indices = valid_context_indices.index_select(
                0, context_offsets
            )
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
            if feature_chunk.numel() and not bool(
                torch.isfinite(feature_chunk).all().item()
            ):
                raise ValueError(
                    "TabPFNFeatureAligner received non-finite raw feature values."
                )
            aligned_chunk = self._align_1d_feature_attention_chunk(
                feature_chunk,
                feature_embeddings=feature_embedding_chunk,
                feature_embedding_chunker=local_feature_embedding_chunker,
            )
            output_flat[flat_context_indices, object_indices] = aligned_chunk.to(
                device=features.device, dtype=features.dtype
            )
        return output
