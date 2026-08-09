#!/usr/bin/env python3
"""Regenerate the freeze carrier at config/line_graph_log_freeze.json from the study manifest.

The carrier records the manifest hash, the per-arm digests, the per-profile row and fold digests, and the submodule pin map.
Editing the manifest without regenerating the carrier leaves the two inconsistent, and load_log_study_manifest then refuses to load.

resolved_cv_base and runtime_data resolve against the staged case bank, which this script does not read, and description is prose, so all three are carried forward from the existing carrier.
Everything else is rederived, including the submodule pin map, which comes from the gitlinks in the working tree.

Run it as a module: python -m scripts.line_graph.generate_log_freeze_contract
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import textwrap
from pathlib import Path

from config.line_graph_log_study import (
    DEFAULT_LOG_STUDY_MANIFEST_PATH,
    LoadedLogStudyManifest,
    _decode_json_without_duplicate_keys,
    _validate_manifest,
    _file_sha256,
)
from scripts.line_graph.utils import FROZEN_SUBMODULE_KIND_BY_PATH

_REPO_ROOT = Path(__file__).resolve().parents[2]
CARRIER_PATH = _REPO_ROOT / "config" / "line_graph_log_freeze.json"
CARRIED_FORWARD = ("description", "resolved_cv_base", "runtime_data")


def _load_manifest_unvalidated() -> LoadedLogStudyManifest:
    """Load the manifest with the freeze check bypassed, so the carrier can be rederived."""
    path = Path(DEFAULT_LOG_STUDY_MANIFEST_PATH).resolve()
    raw = path.read_bytes()
    payload = _decode_json_without_duplicate_keys(
        raw, surface=f"LoG study manifest at {path}"
    )
    if not isinstance(payload, dict):
        raise ValueError("LoG study manifest root must be an object.")
    arms = _validate_manifest(payload)
    return LoadedLogStudyManifest(
        path=path,
        file_sha256=_file_sha256(path),
        payload=payload,
        arms=arms,
        hpo_profile_name=str(payload["protocol"]["default_hpo_profile"]),
    )


def _live_submodule_pin_map() -> list[dict[str, str]]:
    """Return the pin map for the frozen submodules, from the live gitlinks."""
    listing = subprocess.run(
        ["git", "ls-tree", "HEAD"] + sorted(FROZEN_SUBMODULE_KIND_BY_PATH),
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    gitlinks: dict[str, str] = {}
    for line in listing:
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "commit":
            gitlinks[path.strip()] = parts[2]
    missing = sorted(set(FROZEN_SUBMODULE_KIND_BY_PATH) - set(gitlinks))
    if missing:
        raise SystemExit(
            "Frozen submodules have no gitlink in HEAD: %s.\n"
            "Fix FROZEN_SUBMODULE_KIND_BY_PATH or register the submodule; do "
            "not write a contract that names a submodule the tree lacks."
            % ", ".join(missing)
        )
    return [
        {
            "gitlink": gitlinks[path],
            "kind": FROZEN_SUBMODULE_KIND_BY_PATH[path],
            "path": path,
        }
        for path in sorted(FROZEN_SUBMODULE_KIND_BY_PATH)
    ]


def build_contract() -> dict[str, object]:
    manifest = _load_manifest_unvalidated()
    existing = json.loads(CARRIER_PATH.read_text(encoding="utf-8"))
    for field in CARRIED_FORWARD:
        if field not in existing:
            raise SystemExit(
                "Existing carrier lacks %r, which cannot be derived from the "
                "manifest. Restore it before regenerating." % field
            )
    resolved_cv_base = existing["resolved_cv_base"]
    derived = manifest.derive_freeze_fields(
        resolved_cv_base=resolved_cv_base,
        case_to_group=resolved_cv_base["case_to_leakage_group"],
    )
    freeze_ref = manifest.payload["freeze"]
    return {
        "schema_version": freeze_ref["schema_version"],
        "description": existing["description"],
        "log_study_manifest_sha256": manifest.file_sha256,
        "hpo_seeds": list(manifest.hpo_seeds),
        "post_hpo_seeds": list(manifest.post_hpo_seeds),
        "selection_scope": "per_arm",
        "winner_count": len(manifest.promotion_eligible_arms),
        "selected_step_field": "selected_common_step",
        "split": manifest.payload["split"],
        "evaluation_inventory": manifest.payload["evaluation_inventory"],
        "projection_manifest_binding": derived["projection_manifest_binding"],
        "resolved_cv_base": resolved_cv_base,
        "resolved_cv_profiles": derived["resolved_cv_profiles"],
        "runtime_data": existing["runtime_data"],
        "hpo_profiles": derived["hpo_profiles"],
        "submodule_pin_map": _live_submodule_pin_map(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if the committed carrier differs from the derivation.",
    )
    mode.add_argument("--write", action="store_true", help="Rewrite the carrier.")
    args = parser.parse_args(argv)

    contract = build_contract()
    rendered = json.dumps(contract, indent=2, sort_keys=True) + "\n"
    if args.check:
        # Compare the parsed values, not the bytes, so a checkout with CRLF
        # endings or different JSON formatting does not report as stale.
        current = json.loads(CARRIER_PATH.read_text(encoding="utf-8"))
        if contract == current:
            print("LoG freeze carrier matches the manifest derivation.")
            return 0
        print(
            "LoG freeze carrier does not match the manifest derivation. "
            "Regenerate with --write.",
            file=sys.stderr,
        )
        return 1
    CARRIER_PATH.write_text(rendered, encoding="utf-8", newline="\n")
    print("Wrote %s" % CARRIER_PATH.relative_to(_REPO_ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
