"""Synthetic split records for hyperparameter search tests."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

SPLIT_RECORD_LOADER = "mi.importance.hpo.protocol.load_structural_program_split_record"
SPLIT_IDENTITY_SHA256 = "a" * 64


def fake_split_record(
    *,
    trainval_case_ids: Sequence[str],
    test_case_ids: Sequence[str],
    held_out_skeleton_ids: Sequence[str],
    split_identity_sha256: str = SPLIT_IDENTITY_SHA256,
) -> SimpleNamespace:
    """Return a split record that contains only the given cases."""
    return SimpleNamespace(
        trainval_case_ids=tuple(trainval_case_ids),
        test_case_ids=tuple(test_case_ids),
        held_out_skeleton_ids=tuple(held_out_skeleton_ids),
        split_identity_sha256=split_identity_sha256,
    )
