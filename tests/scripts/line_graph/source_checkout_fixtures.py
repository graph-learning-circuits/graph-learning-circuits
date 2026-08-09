from __future__ import annotations

from copy import deepcopy
from typing import Any


def fake_source_checkout(
    *,
    digest: str = "test-source-tree",
    branch: str = "test-branch",
    dirty: bool = False,
) -> dict[str, object]:
    return {
        "git": {
            "available": True,
            "commit": "test-commit",
            "branch": branch,
            "dirty": dirty,
            "status_porcelain_sha256": "0" * 64,
            "submodule_status_sha256": "1" * 64,
            "submodule_status_available": True,
        },
        "source_tree_digest": {
            "algorithm": "sha256",
            "paths": ["tests"],
            "suffixes": [".py"],
            "file_count": 1,
            "sha256": digest,
        },
    }


def patch_source_checkout_provenance(
    monkeypatch: Any,
    *targets: object,
    source_checkout: dict[str, object] | None = None,
) -> dict[str, object]:
    current = fake_source_checkout() if source_checkout is None else deepcopy(source_checkout)

    def _build_source_checkout_provenance(*_args: object, **_kwargs: object) -> dict[str, object]:
        return deepcopy(current)

    for target in targets:
        if isinstance(target, str):
            monkeypatch.setattr(target, _build_source_checkout_provenance)
        else:
            monkeypatch.setattr(
                target,
                "build_source_checkout_provenance",
                _build_source_checkout_provenance,
            )
    return deepcopy(current)
