"""The single feature schema the graph learners are built against.

Nodes carry no static features at all; everything a node knows arrives through
message passing.
Edges carry fixed-width operator sketches.
"""

from __future__ import annotations

from typing import Tuple

from mi.graphs.operator_features import OPERATOR_FEATURE_DIM


NODE_DIM = 0
EDGE_DIM = OPERATOR_FEATURE_DIM


def get_dims() -> Tuple[int, int]:
    return NODE_DIM, EDGE_DIM
