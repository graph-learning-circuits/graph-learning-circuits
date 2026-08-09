"""Shared feature-alignment specs for the modular circuit-learning pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index as _integer_index
from typing import TypeAlias

from mi.graphs.neuron_graph import (
    NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
    normalize_neuron_message_implementation,
)
from mi.importance.modular_pipeline import (
    FEATURE_ALIGNMENT_FEATURE_ATTENTION,
    FEATURE_ALIGNMENT_TOP_K,
    FEATURE_CREATION_RAW,
    feature_alignment_uses_feature_attention,
)


# The neuron graph backend has its own feature contract but is not selectable
# through ``mi.importance.modular_pipeline``, so its alignment token lives here
# beside the spec that owns it rather than in the option algebra.
FEATURE_ALIGNMENT_NEURON = "neuron_features"

_FEATURE_ATTENTION_FEATURE_CREATIONS = frozenset({FEATURE_CREATION_RAW})

_FEATURE_ATTENTION_ROLE_SLOT_COUNTS = {FEATURE_CREATION_RAW: 6}

FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE = "tabpfn_1d_feature_module"


def _coerce_positive_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, not a boolean.")
    try:
        resolved = _integer_index(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer.") from exc
    if resolved <= 0:
        raise ValueError(f"{field_name} must be positive.")
    return resolved


@dataclass(frozen=True)
class TopKFeatureAlignmentSpec:
    """Dense SVD top-k truncation aligned to the graph-learner input width."""

    top_k: int
    alignment_kind: str = FEATURE_ALIGNMENT_TOP_K

    def __post_init__(self) -> None:
        if int(self.top_k) <= 0:
            raise ValueError("TopKFeatureAlignmentSpec.top_k must be positive.")

    @property
    def input_dim(self) -> int:
        return 4 * int(self.top_k)

    def to_dict(self) -> dict[str, int | str]:
        return {
            "alignment_kind": self.alignment_kind,
            "top_k": int(self.top_k),
            "input_dim": int(self.input_dim),
        }


@dataclass(frozen=True)
class FeatureAttentionAlignmentSpec:
    """Trainable per-feature attention alignment.

    ``input_dim`` is the graph-learner input width.
    ``role_dim`` is the per-role TabPFN feature-attention width.
    """

    input_dim: int
    feature_creation: str | None = None
    role_dim: int | None = None
    role_slot_count: int | None = None
    component_node_roles: bool = False
    num_layers: int | None = None
    num_heads: int | None = None
    feature_attention_contract: str | None = (
        FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
    )
    alignment_kind: str = FEATURE_ALIGNMENT_FEATURE_ATTENTION

    def __post_init__(self) -> None:
        if not feature_alignment_uses_feature_attention(str(self.alignment_kind)):
            valid_kinds = tuple(
                sorted(
                    (
                        FEATURE_ALIGNMENT_FEATURE_ATTENTION,
                    )
                )
            )
            raise ValueError(
                "FeatureAttentionAlignmentSpec.alignment_kind must be one of "
                f"{valid_kinds}, got {self.alignment_kind!r}."
            )
        if int(self.input_dim) <= 0:
            raise ValueError("FeatureAttentionAlignmentSpec.input_dim must be positive.")
        if not isinstance(self.component_node_roles, bool):
            raise ValueError(
                "FeatureAttentionAlignmentSpec.component_node_roles must be a boolean."
            )
        if self.role_dim is not None and int(self.role_dim) <= 0:
            raise ValueError("FeatureAttentionAlignmentSpec.role_dim must be positive.")
        if self.role_slot_count is not None and int(self.role_slot_count) <= 0:
            raise ValueError("FeatureAttentionAlignmentSpec.role_slot_count must be positive.")
        if self.role_dim is not None and self.role_slot_count is not None:
            derived_input_dim = int(self.role_dim) * int(self.role_slot_count)
            if int(self.input_dim) != derived_input_dim:
                raise ValueError(
                    "FeatureAttentionAlignmentSpec.input_dim must equal "
                    "role_dim * role_slot_count when both are provided."
                )
        if self.component_node_roles and self.feature_creation != FEATURE_CREATION_RAW:
            raise ValueError(
                "FeatureAttentionAlignmentSpec.component_node_roles requires "
                f"feature_creation={FEATURE_CREATION_RAW!r}."
            )
        if self.feature_creation is not None:
            expected_role_slot_count = (
                3
                if self.component_node_roles
                else _FEATURE_ATTENTION_ROLE_SLOT_COUNTS.get(
                    str(self.feature_creation)
                )
            )
            if (
                expected_role_slot_count is not None
                and self.role_slot_count is not None
                and int(self.role_slot_count) != int(expected_role_slot_count)
            ):
                raise ValueError(
                    "FeatureAttentionAlignmentSpec.role_slot_count must match "
                    f"feature_creation={self.feature_creation!r}: "
                    f"{self.role_slot_count} != {expected_role_slot_count}."
                )
        if self.num_layers is not None and int(self.num_layers) <= 0:
            raise ValueError("FeatureAttentionAlignmentSpec.num_layers must be positive.")
        if self.num_heads is not None and int(self.num_heads) <= 0:
            raise ValueError("FeatureAttentionAlignmentSpec.num_heads must be positive.")
        head_width_dim = int(self.role_dim if self.role_dim is not None else self.input_dim)
        if self.num_heads is not None and head_width_dim % int(self.num_heads) != 0:
            raise ValueError(
                "FeatureAttentionAlignmentSpec role_dim must be divisible by num_heads."
            )
        if (
            self.feature_attention_contract
            != FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE
        ):
            raise ValueError(
                "FeatureAttentionAlignmentSpec.feature_attention_contract must be "
                f"{FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE!r}."
            )
        if (
            self.feature_creation is not None
            and str(self.feature_creation) not in _FEATURE_ATTENTION_FEATURE_CREATIONS
        ):
            raise ValueError(
                "FeatureAttentionAlignmentSpec.feature_creation must be one of "
                f"{tuple(sorted(_FEATURE_ATTENTION_FEATURE_CREATIONS))}, got {self.feature_creation!r}."
            )

    def to_dict(self) -> dict[str, int | str]:
        payload: dict[str, int | str] = {
            "alignment_kind": self.alignment_kind,
            "input_dim": int(self.input_dim),
        }
        if feature_alignment_uses_feature_attention(str(self.alignment_kind)):
            if self.feature_attention_contract is None:
                raise ValueError(
                    "FeatureAttentionAlignmentSpec.feature_attention_contract is required."
                )
            payload["feature_attention_contract"] = str(self.feature_attention_contract)
        if self.feature_creation is not None:
            payload["feature_creation"] = str(self.feature_creation)
        if self.role_dim is not None:
            payload["role_dim"] = int(self.role_dim)
        if self.role_slot_count is not None:
            payload["role_slot_count"] = int(self.role_slot_count)
        if self.component_node_roles:
            payload["component_node_roles"] = True
        if self.num_layers is not None:
            payload["num_layers"] = int(self.num_layers)
        if self.num_heads is not None:
            payload["num_heads"] = int(self.num_heads)
        return payload


@dataclass(frozen=True)
class NeuronFeatureAlignmentSpec:
    """Direct raw-coordinate feature contract for the neuron graph backend."""

    input_dim: int = 3
    message_implementation: str = NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT
    alignment_kind: str = FEATURE_ALIGNMENT_NEURON

    def __post_init__(self) -> None:
        if str(self.alignment_kind) != FEATURE_ALIGNMENT_NEURON:
            raise ValueError(
                "NeuronFeatureAlignmentSpec.alignment_kind must be "
                f"{FEATURE_ALIGNMENT_NEURON!r}."
            )
        object.__setattr__(
            self,
            "input_dim",
            _coerce_positive_int(
                self.input_dim,
                field_name="NeuronFeatureAlignmentSpec.input_dim",
            ),
        )
        if int(self.input_dim) != 3:
            raise ValueError(
                "NeuronFeatureAlignmentSpec.input_dim must be 3 for the maintained "
                "clean, corrupt, and gradient neuron-coordinate roles."
            )
        object.__setattr__(
            self,
            "message_implementation",
            normalize_neuron_message_implementation(self.message_implementation),
        )

    def to_dict(self) -> dict[str, int | str]:
        return {
            "alignment_kind": self.alignment_kind,
            "input_dim": int(self.input_dim),
            "message_implementation": self.message_implementation,
        }


FeatureAlignmentSpec: TypeAlias = (
    TopKFeatureAlignmentSpec
    | FeatureAttentionAlignmentSpec
    | NeuronFeatureAlignmentSpec
)


def resolve_dense_top_k_for_alignment(
    *,
    feature_alignment_spec: FeatureAlignmentSpec | None,
    top_k: int | None,
) -> int | None:
    """Resolve dense top-k only when no modular aligner is active."""
    if feature_alignment_spec is not None:
        return None
    return None if top_k is None else int(top_k)


def feature_alignment_spec_from_dict(
    payload: dict[str, object] | None,
) -> FeatureAlignmentSpec | None:
    """Parse one serialized alignment spec payload."""
    if payload is None:
        return None
    alignment_kind = str(payload["alignment_kind"])
    if alignment_kind == FEATURE_ALIGNMENT_TOP_K:
        return TopKFeatureAlignmentSpec(top_k=int(payload["top_k"]))
    if alignment_kind == FEATURE_ALIGNMENT_NEURON:
        return NeuronFeatureAlignmentSpec(
            input_dim=int(payload.get("input_dim", 3)),
            message_implementation=str(
                payload.get(
                    "message_implementation",
                    NEURON_MESSAGE_IMPLEMENTATION_EXPLICIT,
                )
            ),
        )
    if feature_alignment_uses_feature_attention(alignment_kind):
        feature_creation = payload.get("feature_creation")
        component_node_roles = payload.get("component_node_roles", False)
        if not isinstance(component_node_roles, bool):
            raise ValueError(
                "FeatureAttentionAlignmentSpec.component_node_roles must be a boolean."
            )
        raw_feature_attention_contract = payload.get("feature_attention_contract")
        if raw_feature_attention_contract in {None, ""}:
            raise ValueError(
                "FeatureAttentionAlignmentSpec.feature_attention_contract is required for maintained "
                "feature-attention artifacts."
            )
        return FeatureAttentionAlignmentSpec(
            input_dim=int(payload["input_dim"]),
            feature_creation=(
                None
                if feature_creation in {None, ""}
                else str(feature_creation)
            ),
            feature_attention_contract=str(raw_feature_attention_contract),
            role_dim=(
                None
                if payload.get("role_dim") in {None, "", 0, "0"}
                else int(payload["role_dim"])
            ),
            role_slot_count=(
                None
                if payload.get("role_slot_count") in {None, "", 0, "0"}
                else int(payload["role_slot_count"])
            ),
            component_node_roles=component_node_roles,
            num_layers=(
                None
                if payload.get("num_layers") in {None, "", 0, "0"}
                else int(payload["num_layers"])
            ),
            num_heads=(
                None
                if payload.get("num_heads") in {None, "", 0, "0"}
                else int(payload["num_heads"])
            ),
            alignment_kind=alignment_kind,
        )
    raise ValueError(f"Unsupported feature-alignment kind {alignment_kind!r}.")


__all__ = [
    "FEATURE_ALIGNMENT_NEURON",
    "FEATURE_ATTENTION_CONTRACT_TABPFN_1D_FEATURE_MODULE",
    "FeatureAlignmentSpec",
    "FeatureAttentionAlignmentSpec",
    "NeuronFeatureAlignmentSpec",
    "TopKFeatureAlignmentSpec",
    "feature_alignment_spec_from_dict",
    "resolve_dense_top_k_for_alignment",
]
