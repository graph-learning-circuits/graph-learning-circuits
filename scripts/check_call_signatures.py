"""Flag calls that pass a keyword the callee does not accept.

Removing a parameter while callers keep passing it survives both import checks and undefined-name checks, and raises TypeError only when the call runs.
Takes a path, defaulting to the repository root, and exits 0 when clean and 1 when anything is reported.

A call is checked only when the callee resolves to a function in this repository, reached either as a module-level name or as self.method(...) on the enclosing class or a base class in the same file.
Calls to a class resolve to __init__, including the generated one on a dataclass.
Everything else is skipped, including attribute calls on arbitrary objects, third-party and star-imported names, decorated callees, and callees taking **kwargs.
A file that does not parse is reported as a finding.

python scripts/check_call_signatures.py --self-test runs the check on known-bad input and proves it still fails there.
"""

from __future__ import annotations

import argparse
import ast
import sys
import textwrap
from dataclasses import dataclass, field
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

# Decorators that leave the wrapped signature intact. Under any other decorator
# the callable a caller reaches need not be the visible ``def``, and the call is
# skipped.
SIGNATURE_PRESERVING_DECORATORS = frozenset(
    {
        "staticmethod",
        "classmethod",
        "property",
        "abstractmethod",
        "override",
        "cached_property",
        "setter",
        "getter",
        "deleter",
    }
)

# Import roots that resolve to this repository rather than to a dependency.
PROJECT_IMPORT_ROOTS = ("mi", "scripts", "config", "tests", "release")


@dataclass(frozen=True)
class Callee:
    """One resolved definition and the keywords it will accept."""

    qualified_name: str
    accepted: frozenset[str] | None  # None means it takes **kwargs.


@dataclass(frozen=True)
class ParseFailure:
    """A file the check could not parse, which counts as a finding."""

    path: Path
    reason: str

    def render(self, root: Path) -> str:
        return (
            f"{self.path.relative_to(root)}: could not be parsed, so no call in "
            f"it was checked and nothing it defines was indexed -- {self.reason}"
        )


@dataclass
class ModuleFacts:
    """What one file defines at module level and what it imports by name."""

    path: Path
    tree: ast.Module
    dotted_name: str
    functions: dict[str, ast.AST] = field(default_factory=dict)
    classes: dict[str, ast.ClassDef] = field(default_factory=dict)
    imported_from: dict[str, str] = field(default_factory=dict)
    shadowed: set[str] = field(default_factory=set)
    has_star_import: bool = False


def _decorator_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _decorator_name(node.func)
    return ""


def _signature_is_trustworthy(node) -> bool:
    return all(
        _decorator_name(decorator) in SIGNATURE_PRESERVING_DECORATORS
        for decorator in node.decorator_list
    )


def _is_dataclass(node: ast.ClassDef) -> bool:
    return any(
        _decorator_name(decorator) == "dataclass" for decorator in node.decorator_list
    )


def _accepted_from_function(node) -> frozenset[str] | None:
    if node.args.kwarg is not None:
        return None
    names = {argument.arg for argument in node.args.args}
    names |= {argument.arg for argument in node.args.kwonlyargs}
    names |= {argument.arg for argument in node.args.posonlyargs}
    return frozenset(names)


def _accepted_from_dataclass(node: ast.ClassDef) -> frozenset[str]:
    """Fields a generated dataclass ``__init__`` accepts, including inherited."""
    return frozenset(
        statement.target.id
        for statement in node.body
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)
    )


def _dotted_module_name(path: Path, root: Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    parts = list(relative.parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def collect_module_facts(path: Path, root: Path) -> ModuleFacts | ParseFailure:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, UnicodeDecodeError) as exc:
        return ParseFailure(path=path, reason=str(exc))
    facts = ModuleFacts(path=path, tree=tree, dotted_name=_dotted_module_name(path, root))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            facts.functions[node.name] = node
        elif isinstance(node, ast.ClassDef):
            facts.classes[node.name] = node
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                facts.has_star_import = True
                continue
            if node.module is None or node.level:
                continue
            for alias in node.names:
                facts.imported_from[alias.asname or alias.name] = (
                    f"{node.module}.{alias.name}"
                )
    # A name rebound at module level after its def may not be the def any more.
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    facts.shadowed.add(target.id)
    return facts


class SignatureIndex:
    """Every module-level definition in the repository, addressable by name."""

    def __init__(self, modules: dict[str, ModuleFacts]) -> None:
        self._modules = modules

    def callee_for_definition(self, node, qualified_name: str) -> Callee | None:
        if isinstance(node, ast.ClassDef):
            initializer = next(
                (
                    statement
                    for statement in node.body
                    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and statement.name == "__init__"
                ),
                None,
            )
            if initializer is not None:
                if not _signature_is_trustworthy(initializer):
                    return None
                accepted = _accepted_from_function(initializer)
                return Callee(qualified_name, accepted)
            if _is_dataclass(node):
                # Sound only when no base class contributes unreadable fields.
                if node.bases:
                    return None
                return Callee(qualified_name, _accepted_from_dataclass(node))
            return None
        if not _signature_is_trustworthy(node):
            return None
        return Callee(qualified_name, _accepted_from_function(node))

    def resolve_bare_name(self, name: str, facts: ModuleFacts) -> Callee | None:
        if name in facts.shadowed:
            return None
        if name in facts.functions:
            return self.callee_for_definition(
                facts.functions[name], f"{facts.dotted_name}.{name}"
            )
        if name in facts.classes:
            return self.callee_for_definition(
                facts.classes[name], f"{facts.dotted_name}.{name}"
            )
        target = facts.imported_from.get(name)
        if target is None:
            return None
        module_name, _, attribute = target.rpartition(".")
        if not module_name.split(".")[0] in PROJECT_IMPORT_ROOTS:
            return None
        source = self._modules.get(module_name)
        if source is None or source.has_star_import or attribute in source.shadowed:
            return None
        definition = source.functions.get(attribute) or source.classes.get(attribute)
        if definition is None:
            return None
        return self.callee_for_definition(definition, target)

    def resolve_self_method(
        self,
        method_name: str,
        class_node: ast.ClassDef,
        facts: ModuleFacts,
    ) -> Callee | None:
        seen: set[str] = set()
        pending = [class_node]
        while pending:
            current = pending.pop(0)
            if current.name in seen:
                continue
            seen.add(current.name)
            for statement in current.body:
                if (
                    isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and statement.name == method_name
                ):
                    if not _signature_is_trustworthy(statement):
                        return None
                    return Callee(
                        f"{facts.dotted_name}.{current.name}.{method_name}",
                        _accepted_from_function(statement),
                    )
            for base in current.bases:
                base_name = base.id if isinstance(base, ast.Name) else None
                if base_name and base_name in facts.classes:
                    pending.append(facts.classes[base_name])
                else:
                    # An unreadable base may define the method; stay silent.
                    return None
        return None


@dataclass(frozen=True)
class Finding:
    path: Path
    lineno: int
    callee: str
    keyword: str

    def render(self, root: Path) -> str:
        relative = self.path.relative_to(root)
        return (
            f"{relative}:{self.lineno}: {self.callee}() does not accept "
            f"keyword {self.keyword!r}"
        )


def _iter_calls_with_scope(facts: ModuleFacts):
    """Yield each call with the class body it sits in, if any."""

    def walk(node, current_class: ast.ClassDef | None):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                yield from walk(child, child)
                continue
            if isinstance(child, ast.Call):
                yield child, current_class
            yield from walk(child, current_class)

    yield from walk(facts.tree, None)


def check_module(facts: ModuleFacts, index: SignatureIndex) -> list[Finding]:
    if facts.has_star_import:
        return []
    findings: list[Finding] = []
    for call, enclosing_class in _iter_calls_with_scope(facts):
        if not call.keywords:
            continue
        function = call.func
        callee: Callee | None = None
        if isinstance(function, ast.Name):
            callee = index.resolve_bare_name(function.id, facts)
        elif (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id == "self"
            and enclosing_class is not None
        ):
            callee = index.resolve_self_method(function.attr, enclosing_class, facts)
        if callee is None or callee.accepted is None:
            continue
        for keyword in call.keywords:
            if keyword.arg is None:
                continue
            if keyword.arg not in callee.accepted:
                findings.append(
                    Finding(
                        path=facts.path,
                        lineno=call.lineno,
                        callee=callee.qualified_name,
                        keyword=keyword.arg,
                    )
                )
    return findings


def iter_python_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        if SKIP_DIRECTORY_NAMES & set(path.relative_to(root).parts):
            continue
        yield path


def run(root: Path) -> list[Finding | ParseFailure]:
    modules: dict[str, ModuleFacts] = {}
    ordered: list[ModuleFacts] = []
    findings: list[Finding | ParseFailure] = []
    for path in iter_python_files(root):
        facts = collect_module_facts(path, root)
        if isinstance(facts, ParseFailure):
            findings.append(facts)
            continue
        modules[facts.dotted_name] = facts
        ordered.append(facts)
    index = SignatureIndex(modules)
    for facts in ordered:
        findings.extend(check_module(facts, index))
    return findings


def self_test() -> int:
    """Run the check on known-bad and known-good input and report whether it fires correctly."""
    import tempfile

    bad_call = (
        "src/mi/thing.py",
        "def build(alpha):\n    return alpha\n",
        "from mi.thing import build\n\nbuild(alpha=1, beta=2)\n",
    )
    cases = (
        ("known-bad unaccepted keyword", bad_call, True),
        (
            "known-bad syntax error",
            ("src/mi/thing.py", "def (:\n", "value = 1\n"),
            True,
        ),
        (
            "known-good",
            (
                "src/mi/thing.py",
                "def build(alpha, beta):\n    return alpha\n",
                "from mi.thing import build\n\nbuild(alpha=1, beta=2)\n",
            ),
            False,
        ),
    )
    failures = []
    for label, (target, target_source, caller_source), expect_hit in cases:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_path = root / target
            target_path.parent.mkdir(parents=True)
            target_path.write_text(target_source, encoding="utf-8")
            (root / "caller.py").write_text(caller_source, encoding="utf-8")
            hit = bool(run(root))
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
    findings = run(root)
    for finding in findings:
        print(finding.render(root))
    unparseable = sum(1 for finding in findings if isinstance(finding, ParseFailure))
    print(f"{len(findings) - unparseable} call-signature finding(s)")
    if unparseable:
        print(
            f"{unparseable} unparseable file(s) -- this check cannot certify a "
            "file it could not read"
        )
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
