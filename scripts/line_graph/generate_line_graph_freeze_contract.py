"""Write the freeze contract for the line-graph hyperparameter search to config/line_graph_freeze.json.

The contract digests the study as it executes: the selection catalog and its per-selection config digests, the trainer and backend grids, the selection metric and tie-break rule, the seed and support-example counts, the residual-scale default, the submodule pins, the spec digests, the held-out eval case IDs, and the resolved cross-validation folds.
Later drift in any of them then fails tests/scripts/line_graph/test_line_graph_freeze_contract.py.

Every section except structural_split is computed from the source tree alone.
structural_split resolves fold membership from config/interpbench_structural_split.json against the staged case bank, so writing a complete contract needs the staged data.

Run it as a module: python -m scripts.line_graph.generate_line_graph_freeze_contract
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from config.line_graph_hpo import (
    LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE,
    LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES,
    LINE_GRAPH_HPO_PROFILES,
    LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT,
    LINE_GRAPH_POST_HPO_N_SEEDS,
    LINE_GRAPH_SHARED_GRIDS_BY_PROFILE,
    LineGraphHPOSelectionEntry,
    enumerate_line_graph_hpo_configs,
)
from mi.importance.learned.backends.directed_graph_adapter import (
    DEFAULT_RESIDUAL_SCALE_INIT,
)
from mi.importance.training.selection_metrics import selection_metric_direction
from mi.utils.paths import get_repo_root
from scripts.line_graph.utils import (
    SUBMODULE_KIND_CODE,
    SUBMODULE_KIND_SCIENTIFIC,
    classify_submodule_kind,
)

# --------------------------------------------------------------------------------------------
# Frozen scalar declarations. These are the current-behavior study constants; the locking test
# asserts the committed contract matches them and, where a live source exists, that the live
# source still agrees.
# --------------------------------------------------------------------------------------------

SCHEMA_VERSION = 1

CONTRACT_DESCRIPTION = (
    "Machine-consumed freeze contract for the maintained line-graph HPO study: it digests the "
    "executable modular-selection catalog, the effective full-profile search grid, the pinned "
    "dependency submodules, the committed split and eval spec digests, and the resolved "
    "structural cross-validation folds so that any drift fails a locking test."
)

# The selection metric and its optimization direction (current behavior only).
SELECTION_METRIC_NAME = "auroc"
SELECTION_METRIC_DIRECTION = "max"

# The explicit deterministic winner rule: highest selection metric, ties broken by the
# ascending enumerated config index, then by the ascending canonical config-content digest.
TIE_BREAK_RULE: dict[str, str] = {
    "primary": "selection_metric",
    "primary_direction": "max",
    "secondary": "config_idx",
    "secondary_order": "ascending",
    "tertiary": "canonical_config_content_sha256",
    "tertiary_order": "ascending",
}

# Files whose committed bytes are pinned by SHA-256 in ``spec_digests`` (repo-root-relative).
SPEC_DIGEST_RELATIVE_PATHS: tuple[str, ...] = (
    "config/interpbench_structural_split.json",
    "config/interpbench_eval_contracts.json",
)

# The paper-aligned evaluation contract whose explicit case IDs are recorded.
PAPER_16_CONTRACT_NAME = "paper_16"
EVAL_CONTRACTS_RELATIVE_PATH = "config/interpbench_eval_contracts.json"

# Submodule pin-map classification. The canonical path-to-kind rule lives in
# ``scripts.line_graph.utils.classify_submodule_kind`` and is shared with the launch gate; the
# generator resolves the pins live from ``git ls-tree`` rather than hardcoding them.
EXPECTED_SUBMODULE_COUNT = 9
EXPECTED_CODE_SUBMODULE_COUNT = 9
EXPECTED_SCIENTIFIC_SUBMODULE_COUNT = 0

# Non-circularity guard: none of these may ever appear at the contract's top level.
FORBIDDEN_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "freeze_manifest_digest",
        "self_digest",
        "contract_digest",
        "contract_sha256",
        "manifest_digest",
        "frozen_commit",
        "frozen_commit_sha",
        "commit",
        "commit_sha",
        "sha",
    }
)

DEFAULT_CONTRACT_RELATIVE_PATH = "config/line_graph_freeze.json"


# --------------------------------------------------------------------------------------------
# Canonical, shared helpers. The locking test imports these so the contract and the test agree
# byte-for-byte on serialization, digesting, ordering, and pin classification.
# --------------------------------------------------------------------------------------------


def canonical_contract_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize one contract payload to its canonical, digest-stable bytes."""
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _jsonable_grid(grid: dict[str, Any]) -> dict[str, list[Any]]:
    """Convert one search grid (tuple-valued) to JSON lists."""
    return {key: list(values) for key, values in grid.items()}


def case_id_sort_key(case_id: str) -> tuple[int, int | str]:
    """Order mixed numeric and string case IDs the way the staged split manifest does."""
    text = str(case_id)
    if text.isdigit():
        return (0, int(text))
    return (1, text)


def sorted_case_ids(case_ids: Any) -> list[str]:
    """Return case IDs as a deterministically sorted list of strings."""
    return sorted((str(case_id) for case_id in case_ids), key=case_id_sort_key)


def _enumerate_selection_configs(
    entry: LineGraphHPOSelectionEntry,
) -> list[dict[str, Any]]:
    """Enumerate one selection's effective full-profile config dicts."""
    return enumerate_line_graph_hpo_configs(
        entry.modular_selection.graph_learning,
        search_profile="full",
        modular_selection=entry.modular_selection,
    )


def _digest_config_dicts(configs: list[dict[str, Any]]) -> str:
    """Digest an enumerated config list per the frozen canonical serialization.

    The digest is SHA-256 over the canonically serialized list of the exact per-config dicts, so
    any grid or override drift that changes the enumerated configs changes the digest.
    """
    serialized = "".join(
        json.dumps(config, sort_keys=True, default=str) for config in configs
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def compute_selection_config_digest(entry: LineGraphHPOSelectionEntry) -> str:
    """Digest one selection's enumerated effective full-profile config dicts."""
    return _digest_config_dicts(_enumerate_selection_configs(entry))


def build_selection_record(entry: LineGraphHPOSelectionEntry) -> dict[str, Any]:
    """Build one ordered selection record for the contract."""
    selection = entry.modular_selection
    configs = _enumerate_selection_configs(entry)
    return {
        "name": entry.name,
        "feature_creation": selection.feature_creation,
        "feature_alignment": selection.feature_alignment,
        "graph_transformation": selection.graph_transformation,
        "graph_learning": selection.graph_learning,
        "graph_connectivity": selection.graph_connectivity,
        "effective_full_config_count": len(configs),
        "config_digest": _digest_config_dicts(configs),
    }


def build_selections() -> list[dict[str, Any]]:
    """Build the ordered list of selection records in executable-catalog order."""
    return [
        build_selection_record(entry)
        for entry in LINE_GRAPH_EXECUTABLE_HPO_SELECTION_ENTRIES
    ]


def total_full_config_count(selections: list[dict[str, Any]]) -> int:
    """Sum the effective full-profile config counts across selections."""
    return sum(int(record["effective_full_config_count"]) for record in selections)


def build_trainer_grid_full() -> dict[str, list[Any]]:
    """Return the ``full`` shared/trainer grid as JSON lists."""
    return _jsonable_grid(LINE_GRAPH_SHARED_GRIDS_BY_PROFILE["full"])


def build_backend_grids_full() -> dict[str, dict[str, list[Any]]]:
    """Return the ``full`` per-backend grids as JSON lists, keyed by backend name."""
    return {
        backend: _jsonable_grid(grid)
        for backend, grid in LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE["full"].items()
    }


def _verify_residual_scale_absent_from_grids() -> float:
    """Confirm no profile grid exposes a residual-scale knob and return the fixed default."""
    for profile in LINE_GRAPH_HPO_PROFILES:
        grid_keys: set[str] = set(LINE_GRAPH_SHARED_GRIDS_BY_PROFILE[profile])
        for backend_grid in LINE_GRAPH_BACKEND_GRIDS_BY_PROFILE[profile].values():
            grid_keys.update(backend_grid)
        residual_keys = {key for key in grid_keys if "residual" in key}
        if residual_keys:
            raise ValueError(
                f"Profile {profile!r} exposes a residual-scale knob {sorted(residual_keys)}; "
                "the residual-scale default must remain a fixed, non-searched initialization."
            )
    return float(DEFAULT_RESIDUAL_SCALE_INIT)


def _git_output(repo_root: Path, *args: str) -> str:
    """Run one read-only git command in ``repo_root`` and return its stdout."""
    completed = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout


def resolve_submodule_pin_map(repo_root: Path) -> list[dict[str, str]]:
    """Resolve the pinned submodule gitlinks live from the committed tree.

    Reads ``git ls-tree -r HEAD`` and keeps the gitlink (mode ``160000``) entries, so the pins
    are the exact commits the superproject records without needing initialized submodules.
    """
    entries: list[dict[str, str]] = []
    for line in _git_output(repo_root, "ls-tree", "-r", "HEAD").splitlines():
        if not line.strip():
            continue
        meta, _, path = line.partition("\t")
        fields = meta.split()
        if len(fields) < 3 or fields[0] != "160000":
            continue
        gitlink = fields[2]
        entries.append(
            {
                "path": path,
                "gitlink": gitlink,
                "kind": classify_submodule_kind(path),
            }
        )
    entries.sort(key=lambda entry: entry["path"])
    _validate_submodule_pin_map(entries)
    return entries


def _validate_submodule_pin_map(entries: list[dict[str, str]]) -> None:
    """Fail closed if the pin map departs from the frozen 9-code / 0-scientific shape."""
    if len(entries) != EXPECTED_SUBMODULE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SUBMODULE_COUNT} pinned submodules, resolved {len(entries)}: "
            f"{[entry['path'] for entry in entries]}."
        )
    code = [entry for entry in entries if entry["kind"] == SUBMODULE_KIND_CODE]
    scientific = [entry for entry in entries if entry["kind"] == SUBMODULE_KIND_SCIENTIFIC]
    if len(code) != EXPECTED_CODE_SUBMODULE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CODE_SUBMODULE_COUNT} code submodules, resolved {len(code)}: "
            f"{[entry['path'] for entry in code]}."
        )
    if len(scientific) != EXPECTED_SCIENTIFIC_SUBMODULE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SCIENTIFIC_SUBMODULE_COUNT} scientific submodules, resolved "
            f"{len(scientific)}: {[entry['path'] for entry in scientific]}."
        )
    for entry in entries:
        if len(entry["gitlink"]) != 40 or not _is_hex(entry["gitlink"]):
            raise ValueError(
                f"Submodule pin {entry['path']!r} has a non-SHA gitlink {entry['gitlink']!r}."
            )


def _is_hex(value: str) -> bool:
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def compute_spec_digests(repo_root: Path) -> dict[str, str]:
    """SHA-256 the committed bytes of each pinned spec file."""
    digests: dict[str, str] = {}
    for relative_path in SPEC_DIGEST_RELATIVE_PATHS:
        file_bytes = (repo_root / relative_path).read_bytes()
        digests[relative_path] = hashlib.sha256(file_bytes).hexdigest()
    return digests


def read_paper_16_eval_case_ids(repo_root: Path) -> list[str]:
    """Read the ``paper_16`` evaluation contract's explicit case IDs from the committed JSON."""
    payload = json.loads((repo_root / EVAL_CONTRACTS_RELATIVE_PATH).read_text(encoding="utf-8"))
    for contract in payload.get("contracts", []):
        if contract.get("name") == PAPER_16_CONTRACT_NAME:
            case_ids = contract.get("case_ids")
            if not isinstance(case_ids, list) or not case_ids:
                raise ValueError(
                    f"Eval contract {PAPER_16_CONTRACT_NAME!r} has no explicit case_ids."
                )
            return [str(case_id) for case_id in case_ids]
    raise ValueError(
        f"Eval contract {PAPER_16_CONTRACT_NAME!r} is absent from {EVAL_CONTRACTS_RELATIVE_PATH}."
    )


def resolve_structural_split(data_root: Path | None = None) -> dict[str, Any]:
    """Resolve the data-derived structural CV fold structure via the study entrypoint.

    Reuses :func:`build_staged_structural_program_split_manifest` (the public, version-gated
    staged loader the HPO worker calls) so the frozen fold membership equals what the study runs.
    The staged case bank must be present, so this runs on the cluster.
    """
    # Imported lazily so the deterministic sections stay importable without the staged-data
    # program-analysis stack.
    from mi.data.interpbench_program_analysis import (
        build_staged_structural_program_split_manifest,
    )
    from mi.utils.paths import get_data_dir

    resolved_data_root = get_data_dir() if data_root is None else Path(data_root)
    manifest = build_staged_structural_program_split_manifest(data_root=resolved_data_root)

    fold_membership = {
        str(fold.fold_index): sorted_case_ids(fold.val_case_ids)
        for fold in manifest.folds
    }
    return {
        "n_folds": int(manifest.n_folds),
        "train_cv_case_count": len(manifest.trainval_case_ids),
        "leakage_excluded_case_count": len(manifest.excluded_case_ids),
        "train_cv_case_ids": sorted_case_ids(manifest.trainval_case_ids),
        "sealed_structural_test_case_ids": sorted_case_ids(manifest.test_case_ids),
        "fold_membership": fold_membership,
    }


def build_contract_payload(
    *,
    repo_root: Path,
    resolve_folds: bool,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Assemble the full contract payload.

    When ``resolve_folds`` is false, ``structural_split`` is emitted as null for a deterministic
    dry run that needs no staged data; the committed contract must be generated with folds
    resolved.
    """
    residual_scale_init = _verify_residual_scale_absent_from_grids()
    if selection_metric_direction(SELECTION_METRIC_NAME) != SELECTION_METRIC_DIRECTION:
        raise ValueError(
            f"Live selection metric direction for {SELECTION_METRIC_NAME!r} is "
            f"{selection_metric_direction(SELECTION_METRIC_NAME)!r}, not "
            f"{SELECTION_METRIC_DIRECTION!r}."
        )

    selections = build_selections()
    structural_split = (
        resolve_structural_split(data_root=data_root) if resolve_folds else None
    )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "description": CONTRACT_DESCRIPTION,
        "selection_metric": {
            "name": SELECTION_METRIC_NAME,
            "direction": SELECTION_METRIC_DIRECTION,
        },
        "tie_break_rule": dict(TIE_BREAK_RULE),
        "support_example_limit": int(LINE_GRAPH_MAINTAINED_SUPPORT_EXAMPLE_LIMIT),
        "post_hpo_n_seeds": int(LINE_GRAPH_POST_HPO_N_SEEDS),
        "residual_scale_init": residual_scale_init,
        "total_full_config_count": total_full_config_count(selections),
        "selections": selections,
        "trainer_grid_full": build_trainer_grid_full(),
        "backend_grids_full": build_backend_grids_full(),
        "submodule_pin_map": resolve_submodule_pin_map(repo_root),
        "spec_digests": compute_spec_digests(repo_root),
        "structural_split": structural_split,
        "paper_16_eval_case_ids": read_paper_16_eval_case_ids(repo_root),
        "notes": {
            "paper_16_vs_structural_test": (
                "The sealed structural test set holds 17 case IDs; the paper_16 eval contract "
                "holds 16 (it drops case id 39). Both are recorded distinctly."
            ),
            "residual_scale_init": (
                "Fixed initialization default from DEFAULT_RESIDUAL_SCALE_INIT; verified absent "
                "from every profile grid, so it is never searched."
            ),
            "non_circularity": (
                "This contract carries no digest of itself and no top-level frozen commit SHA. "
                "The freeze-manifest digest and the signed commit SHA are bound outside this "
                "file, in the campaign launch contract at sign-off."
            ),
            "structural_split": (
                "Data-derived fold membership resolved through "
                "build_staged_structural_program_split_manifest against the committed split spec "
                "and the staged case bank; null in a --no-resolve-folds dry run."
            ),
        },
    }
    _assert_non_circular(payload)
    return payload


def _assert_non_circular(payload: dict[str, Any]) -> None:
    """Fail closed if any forbidden self-referential key is present at the top level."""
    present = FORBIDDEN_TOP_LEVEL_KEYS.intersection(payload)
    if present:
        raise ValueError(
            f"Contract must not carry self-referential keys {sorted(present)}; the freeze "
            "digest and commit SHA are bound outside this file."
        )


def _default_contract_path(repo_root: Path) -> Path:
    return repo_root / DEFAULT_CONTRACT_RELATIVE_PATH


def _write_contract(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_contract_bytes(payload))


def _check_contract(path: Path, payload: dict[str, Any]) -> int:
    expected = canonical_contract_bytes(payload)
    if not path.exists():
        print(f"Freeze contract {path} is missing; run the generator to create it.", file=sys.stderr)
        return 1
    actual = path.read_bytes()
    if actual == expected:
        print(f"Freeze contract {path} matches the regenerated contract.", file=sys.stderr)
        return 0
    diff = difflib.unified_diff(
        actual.decode("utf-8").splitlines(keepends=True),
        expected.decode("utf-8").splitlines(keepends=True),
        fromfile=f"{path} (committed)",
        tofile=f"{path} (regenerated)",
    )
    sys.stderr.writelines(diff)
    print(f"\nFreeze contract {path} drifted from the regenerated contract.", file=sys.stderr)
    return 1


def _print_summary(payload: dict[str, Any], *, resolve_folds: bool) -> None:
    structural_split = payload.get("structural_split")
    if structural_split is None:
        fold_summary = "structural_split=null (deterministic dry run; folds not resolved)"
    else:
        fold_summary = (
            f"folds={structural_split['n_folds']} "
            f"train_cv={structural_split['train_cv_case_count']} "
            f"excluded={structural_split['leakage_excluded_case_count']} "
            f"sealed_test={len(structural_split['sealed_structural_test_case_ids'])}"
        )
    print(
        "line-graph freeze contract: "
        f"selections={len(payload['selections'])} "
        f"total_full_configs={payload['total_full_config_count']} "
        f"submodules={len(payload['submodule_pin_map'])} "
        f"resolve_folds={resolve_folds} "
        f"{fold_summary}",
        file=sys.stderr,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Contract output path (default: <repo>/config/line_graph_freeze.json).",
    )
    parser.add_argument(
        "--resolve-folds",
        dest="resolve_folds",
        action="store_true",
        default=True,
        help="Resolve cross-validation folds from the staged case bank (default; needs the staged data).",
    )
    parser.add_argument(
        "--no-resolve-folds",
        dest="resolve_folds",
        action="store_false",
        help="Skip fold resolution and write structural_split as null, needing no staged data.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override the staged data root for fold resolution (default: the study's get_data_dir()).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Diff the regenerated contract against the committed file without rewriting it.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = get_repo_root()
    output_path = args.output if args.output is not None else _default_contract_path(repo_root)

    payload = build_contract_payload(
        repo_root=repo_root,
        resolve_folds=args.resolve_folds,
        data_root=args.data_root,
    )
    _print_summary(payload, resolve_folds=args.resolve_folds)

    if args.check:
        return _check_contract(output_path, payload)

    _write_contract(output_path, payload)
    print(f"Wrote freeze contract to {output_path}.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
