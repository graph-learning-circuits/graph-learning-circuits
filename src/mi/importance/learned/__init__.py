"""Adapters presenting each graph-learning backend through one interface.

Exports resolve lazily: some backends depend on packages that need not be
installed to use the others.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_BACKEND_EXPORTS = {
    "ComponentEdgePromptClassifier",
    "DAGformerConfig",
    "DAGformerLineGraphClassifier",
    "DirGNNConfig",
    "DirGNNLineGraphClassifier",
    "DirectedGraphConvCore",
    "ENDPOINT_COMBINE_LEGACY_INTERACTIONS",
    "ENDPOINT_COMBINE_ORDERED_MLP",
    "ENDPOINT_POOL_FIXED_MEAN",
    "ENDPOINT_POOL_ROLE_CONDITIONED_DEEPSETS",
    "DeepSetsPool",
    "FeatureAttentionConfig",
    "FeatureAttentionHeterographClassifier",
    "FeatureAttentionLineGraphClassifier",
    "HeterographRelationMessagePassingLayer",
    "IdentityComponentEdgeReadout",
    "IndexedComponentEdgeReadout",
    "NeuronDirectedGraphClassifier",
    "NeuronDirectedGraphConfig",
    "NeuronDirectedGraphLayer",
    "NeuronEndpointReadout",
    "PromptPoolDeepSetsReducer",
    "RoleConditionedEndpointDeepSets",
    "RelationAwareDirGNNConv",
    "StructuralHeterographDAGformerClassifier",
    "StructuralHeterographDirGNNClassifier",
    "TabPFNFeatureAligner",
    "TabPFNFeatureAlignerConfig",
    "build_dagformer_adjs",
    "load_tabpfn_base_architecture_module",
    "load_tabpfn_model_config_class",
    "load_tabpfn_module",
    "load_tabpfn_per_feature_transformer_class",
    "tabpfn_root",
    "tabpfn_src_root",
    "WeightedDirGNNConv",
}


def __getattr__(name: str) -> Any:
    if name in _BACKEND_EXPORTS:
        value = getattr(import_module("mi.importance.learned.backends"), name)
        globals()[name] = value
        return value

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _BACKEND_EXPORTS)


__all__ = sorted(_BACKEND_EXPORTS)
