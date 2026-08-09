"""Every fold-run test double must carry the ``protocol`` key production records.

The grouped-CV runner puts ``"protocol": dict(protocol)`` on every fold payload, and the
aggregator refuses a fold run without one.
A double that drops it passes every other check in the suite while certifying a contract
it no longer represents, so the divergence stays invisible until a real run fails.

Two limits on what this catches:

- Only dict literals are read.
  A fold run assembled through ``dict()`` or ``update()``, or returned from a helper
  that builds it dynamically, is invisible here.
  Every fold run in the suite is a literal today; should that change, this narrows
  silently rather than failing, which is its one failure mode.
- A literal counts as a fold run when it carries ``fold_index`` and at least one per-fold
  outcome.
  The outcome requirement is what excludes the two shapes that otherwise look the same:
  a cross-validation split definition, carrying ``fold_index`` and case-id lists, and a
  validation-progress event, carrying ``fold_index`` and ``diagnostics``.
  Neither reaches the aggregator, and neither should need a name-based exemption.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_ROOT = REPO_ROOT / "tests"

RUN_OUTCOME_FIELDS = frozenset(
    {
        "best_metric",
        "best_step",
        "best_metrics",
        "final_metrics",
        "final_loss",
        "metrics_path",
    }
)

# Fold-run literals that legitimately carry no protocol, keyed by the file and
# the function that builds them, with the reason each is exempt. A line number
# would rot on the next edit; a whole-file exemption would hide a real defect in
# the same file. Anything not listed here must carry the key.
ALLOWED_WITHOUT_PROTOCOL: dict[tuple[str, str], str] = {
    (
        "tests/scripts/line_graph/test_log_post_hpo_contract.py",
        "_write_direct_selection_evidence",
    ): (
        "These feed log_post_hpo_contract, which reads only fold_index from "
        "fold_runs and never looks at the protocol. That is a different "
        "consumer from the grouped-CV aggregator this test is named for. The "
        "same module also validates neighbouring fold records by exact key set, "
        "so adding a protocol to satisfy a symmetry nothing checks risks "
        "breaking a passing test. If log_post_hpo_contract ever reads the "
        "protocol, delete this entry rather than widening it."
    ),
}


@dataclass(frozen=True)
class FoldRunLiteral:

    relative_path: str
    lineno: int
    scope: str
    has_protocol: bool

    def render(self) -> str:
        return (
            f"{self.relative_path}:{self.lineno} in {self.scope}() builds a fold "
            "run with no 'protocol'; production records one on every fold payload"
        )


def _relative_path(path: Path, root: Path) -> str:
    """Allowlist keys are repository-relative, so repository files resolve against the
    repository root.
    The self-tests below scan a temporary tree outside it, which still has to yield a
    usable name rather than raising.
    """
    for base in (REPO_ROOT, root):
        try:
            return path.relative_to(base).as_posix()
        except ValueError:
            continue
    return path.as_posix()


def _enclosing_scopes(tree: ast.Module) -> dict[int, str]:
    scopes: dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                scopes.setdefault(id(child), node.name)
    return scopes


def scan_fold_run_literals(root: Path) -> list[FoldRunLiteral]:
    found: list[FoldRunLiteral] = []
    for path in sorted(root.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        # A file that does not parse is exempt from this check entirely, so it
        # fails here rather than passing quietly.
        tree = ast.parse(source, filename=str(path))
        scopes = _enclosing_scopes(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            keys = {
                key.value
                for key in node.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            }
            if "fold_index" not in keys or not keys & RUN_OUTCOME_FIELDS:
                continue
            found.append(
                FoldRunLiteral(
                    relative_path=_relative_path(path, root),
                    lineno=node.lineno,
                    scope=scopes.get(id(node), "<module>"),
                    has_protocol="protocol" in keys,
                )
            )
    return found


def test_every_fold_run_double_carries_the_protocol_production_records() -> None:
    literals = scan_fold_run_literals(TESTS_ROOT)

    assert literals, "found no fold-run doubles at all, so this test proves nothing"
    offenders = [
        literal.render()
        for literal in literals
        if not literal.has_protocol
        and (literal.relative_path, literal.scope) not in ALLOWED_WITHOUT_PROTOCOL
    ]

    assert offenders == []


def test_allowlist_entries_still_describe_a_real_fold_run_double() -> None:
    """An exemption that stops matching anything is a comment pretending to be a rule."""
    literals = scan_fold_run_literals(TESTS_ROOT)
    matched = {
        (literal.relative_path, literal.scope)
        for literal in literals
        if not literal.has_protocol
    }

    assert set(ALLOWED_WITHOUT_PROTOCOL) <= matched


def test_the_scan_fires_on_a_fold_run_double_without_a_protocol(tmp_path) -> None:
    """The scan has to fail on known-bad input before any pass of it means anything."""
    bad = tmp_path / "test_bad_double.py"
    bad.write_text(
        "def _build():\n"
        "    return {\n"
        '        "fold_index": 0,\n'
        '        "best_metric": 0.9,\n'
        '        "metrics_path": "/tmp/m.json",\n'
        "    }\n",
        encoding="utf-8",
    )
    good = tmp_path / "test_good_double.py"
    good.write_text(
        "def _build(protocol):\n"
        "    return {\n"
        '        "fold_index": 0,\n'
        '        "protocol": dict(protocol),\n'
        '        "best_metric": 0.9,\n'
        '        "metrics_path": "/tmp/m.json",\n'
        "    }\n",
        encoding="utf-8",
    )

    scanned = {literal.relative_path.rsplit("/", 1)[-1]: literal for literal in
               scan_fold_run_literals(tmp_path)}

    assert set(scanned) == {"test_bad_double.py", "test_good_double.py"}
    assert scanned["test_bad_double.py"].has_protocol is False
    assert scanned["test_good_double.py"].has_protocol is True
    assert scanned["test_bad_double.py"].scope == "_build"


def test_the_scan_ignores_shapes_that_are_not_fold_runs(tmp_path) -> None:
    """The two near-misses must be excluded structurally, not by allowlist."""
    (tmp_path / "test_near_misses.py").write_text(
        "SPLIT_FOLD = {\n"
        '    "fold_index": 0,\n'
        '    "train_case_ids": ["3"],\n'
        '    "val_case_ids": ["4"],\n'
        "}\n"
        "PROGRESS_EVENT = {\n"
        '    "event": "validation_case",\n'
        '    "fold_index": 0,\n'
        '    "diagnostics": {"valid_contexts": 100},\n'
        "}\n",
        encoding="utf-8",
    )

    assert scan_fold_run_literals(tmp_path) == []
