"""The graph representations a circuit can be learned over.

The names in ``__all__`` resolve on first access rather than at import, so
importing a submodule such as ``mi.graphs.operator_features`` does not pull in
the auto-circuit graph builder.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CircuitGraphBuilder",
    "CircuitGraphData",
    "NODE_DIM",
    "EDGE_DIM",
    "NeuronGraphArtifact",
    "get_dims",
    "build_neuron_graph_artifact",
    "validate_neuron_graph_artifact",
]


def __getattr__(name: str) -> Any:
    if name in {
        "CircuitGraphBuilder",
        "CircuitGraphData",
    }:
        from mi.graphs.from_auto_circuit import (
            CircuitGraphBuilder,
            CircuitGraphData,
        )

        exports = {
            "CircuitGraphBuilder": CircuitGraphBuilder,
            "CircuitGraphData": CircuitGraphData,
        }
        return exports[name]

    if name in {"NODE_DIM", "EDGE_DIM", "get_dims"}:
        from mi.graphs.feature_schema import EDGE_DIM, NODE_DIM, get_dims

        exports = {
            "NODE_DIM": NODE_DIM,
            "EDGE_DIM": EDGE_DIM,
            "get_dims": get_dims,
        }
        return exports[name]

    if name in {
        "NeuronGraphArtifact",
        "build_neuron_graph_artifact",
        "validate_neuron_graph_artifact",
    }:
        from mi.graphs.neuron_graph import (
            NeuronGraphArtifact,
            build_neuron_graph_artifact,
            validate_neuron_graph_artifact,
        )

        exports = {
            "NeuronGraphArtifact": NeuronGraphArtifact,
            "build_neuron_graph_artifact": build_neuron_graph_artifact,
            "validate_neuron_graph_artifact": validate_neuron_graph_artifact,
        }
        return exports[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
