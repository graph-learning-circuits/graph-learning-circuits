"""Feature dimensions for graphs with operator sketch edge features and no node features."""

from __future__ import annotations

from mi.graphs.operator_features import OPERATOR_FEATURE_DIM

NODE_DIM = 0
EDGE_DIM = OPERATOR_FEATURE_DIM


def get_dims() -> tuple[int, int]:
    return NODE_DIM, EDGE_DIM
