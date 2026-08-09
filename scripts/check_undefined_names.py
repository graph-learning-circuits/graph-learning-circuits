"""Flag global names a module references but never binds or imports.

A name used only inside a function body, or only in a string annotation, survives importing the module and fails when the code finally runs.
Takes a path, defaulting to the repository root, and exits 0 when clean and 1 when anything is reported.

Modules using from ... import * cannot be analyzed and are skipped; the output names them.
A file that does not parse is reported as a finding.

python scripts/check_undefined_names.py --self-test runs the check on known-bad input and proves it still fails there.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import symtable
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRECTORY_NAMES = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        "submodules",
        "output",
        ".pytest_cache",
    }
)

# Names the interpreter provides that are not in ``dir(builtins)``.
#
# ``__conditional_annotations__`` is emitted by Python 3.14's deferred-annotation
# machinery for modules that annotate inside a conditional block.  The compiler
# references it, nothing in the source binds it, and ``symtable`` therefore
# reports it as an undefined global on every such module.
IMPLICIT_MODULE_NAMES = frozenset(
    {
        "__builtins__",
        "__conditional_annotations__",
        "__doc__",
        "__file__",
        "__loader__",
        "__name__",
        "__package__",
        "__spec__",
    }
)


@dataclass(frozen=True)
class Finding:
    path: Path
    scope: str
    name: str

    def render(self, root: Path) -> str:
        return (
            f"{self.path.relative_to(root)}: {self.scope!r} references "
            f"undefined global {self.name!r}"
        )


@dataclass(frozen=True)
class Skipped:
    path: Path
    reason: str

    def render(self, root: Path) -> str:
        return f"SKIP {self.path.relative_to(root)}: {self.reason}"


@dataclass(frozen=True)
class ParseFailure:
    """A file the check could not parse, reported as a finding rather than a skip."""

    path: Path
    reason: str

    def render(self, root: Path) -> str:
        return (
            f"{self.path.relative_to(root)}: could not be parsed, so no check "
            f"ran on it -- {self.reason}"
        )


def _has_star_import(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.ImportFrom)
        and any(alias.name == "*" for alias in node.names)
        for node in ast.walk(tree)
    )


def _module_bindings(table: symtable.SymbolTable) -> set[str]:
    return {
        symbol.get_name()
        for symbol in table.get_symbols()
        if symbol.is_assigned() or symbol.is_imported()
    }


def _annotation_expressions(tree: ast.Module):
    """Yield every annotation expression in the module."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arguments = node.args
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                arguments.vararg,
                arguments.kwarg,
            ):
                if argument is not None and argument.annotation is not None:
                    yield argument.annotation
            if node.returns is not None:
                yield node.returns
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            yield node.annotation


def _all_bindings(tree: ast.Module) -> set[str]:
    """Every name bound anywhere in the file, at any nesting depth.

    Annotations are checked against this set, so a name bound in a class body or
    under ``if TYPE_CHECKING`` counts and only a name appearing nowhere is reported.
    """
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)):
            bound.add(node.name)
    return bound


def _annotation_findings(tree: ast.Module, known: set[str], path: Path) -> list[Finding]:
    """Report annotation names that exist nowhere in the file.

    Under ``from __future__ import annotations`` these are stored as strings and
    never evaluated, so ``symtable`` records no reference and nothing raises.
    """
    bound = _all_bindings(tree)
    reported: set[str] = set()
    findings: list[Finding] = []
    for annotation in _annotation_expressions(tree):
        for node in ast.walk(annotation):
            if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load):
                continue
            if node.id in bound or node.id in known or node.id in reported:
                continue
            reported.add(node.id)
            findings.append(Finding(path=path, scope="annotation", name=node.id))
    return findings


def _walk_scopes(scope, module_bindings, known, path, findings) -> None:
    for symbol in scope.get_symbols():
        if not symbol.is_referenced():
            continue
        if symbol.is_local() or symbol.is_parameter() or symbol.is_free():
            continue
        name = symbol.get_name()
        if name in module_bindings or name in known:
            continue
        findings.append(Finding(path=path, scope=scope.get_name(), name=name))
    for child in scope.get_children():
        _walk_scopes(child, module_bindings, known, path, findings)


def check_file(path: Path) -> tuple[list[Finding | ParseFailure], Skipped | None]:
    known = set(dir(builtins)) | IMPLICIT_MODULE_NAMES
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [ParseFailure(path=path, reason=str(exc))], None
    try:
        tree = ast.parse(source, filename=str(path))
        table = symtable.symtable(source, str(path), "exec")
    except (SyntaxError, ValueError) as exc:
        return [ParseFailure(path=path, reason=str(exc))], None
    if _has_star_import(tree):
        return [], Skipped(
            path=path,
            reason="star import makes the global scope unanalyzable",
        )
    findings: list[Finding | ParseFailure] = []
    _walk_scopes(table, _module_bindings(table), known, path, findings)
    findings.extend(_annotation_findings(tree, known, path))
    return findings, None


def iter_python_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        if SKIP_DIRECTORY_NAMES & set(path.relative_to(root).parts):
            continue
        yield path


def run(root: Path) -> tuple[list[Finding | ParseFailure], list[Skipped]]:
    findings: list[Finding | ParseFailure] = []
    skipped: list[Skipped] = []
    for path in iter_python_files(root):
        file_findings, file_skip = check_file(path)
        findings.extend(file_findings)
        if file_skip is not None:
            skipped.append(file_skip)
    return findings, skipped


def self_test() -> int:
    """Run the check on known-bad and known-good input and report whether it fires correctly."""
    import tempfile

    cases = (
        ("known-bad undefined name", "def go():\n    return missing_helper()\n", True),
        ("known-bad syntax error", "def (:\n", True),
        ("known-good", "def go(value):\n    return int(value)\n", False),
    )
    failures = []
    for label, source, expect_hit in cases:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "mi").mkdir(parents=True)
            (root / "src" / "mi" / "thing.py").write_text(source, encoding="utf-8")
            hit = bool(run(root)[0])
            status = "OK" if hit == expect_hit else "FAILED"
            if hit != expect_hit:
                failures.append(label)
            print(
                f"  {label}: expected "
                f"{'a finding' if expect_hit else 'silence'} -> {status}"
            )
    if failures:
        print("\nSELF-TEST FAILED: " + ", ".join(failures))
        return 1
    print(
        "\nSELF-TEST PASSED: the check fires on known-bad input, refuses a file "
        "it cannot parse, and is silent on known-good."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=textwrap.dedent(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=Path(__file__).resolve().parent.parent,
        type=Path,
        help="Repository root to scan.",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    root = args.root.resolve()
    findings, skipped = run(root)
    for skip in skipped:
        print(skip.render(root))
    for finding in findings:
        print(finding.render(root))
    unparseable = sum(1 for finding in findings if isinstance(finding, ParseFailure))
    print(f"{len(findings) - unparseable} undefined-name finding(s)")
    if unparseable:
        print(
            f"{unparseable} unparseable file(s) -- this check cannot certify a "
            "file it could not read"
        )
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
