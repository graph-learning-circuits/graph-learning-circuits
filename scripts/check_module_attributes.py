#!/usr/bin/env python3
"""Report attribute access on a first-party module where the attribute does not exist.

module.FOO escapes both import checks and undefined-name checks: module itself is bound, and there is no from ... import FOO statement to validate, so the access raises only when it runs.
Takes a path, defaulting to the working directory, and exits non-zero when any site is reported.

Modules defining __getattr__ can serve any name, and a star import makes a namespace unknowable, so both are skipped.

python scripts/check_module_attributes.py --self-test runs the check on known-bad input and proves it still fails there.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import textwrap

FIRST_PARTY_ROOTS = ("mi", "scripts", "tests", "config")


def module_file(root: str, dotted: str) -> str | None:
    """Return the file backing a first-party dotted module name, if any."""
    parts = dotted.split(".")
    base = os.path.join("src", *parts) if parts[0] == "mi" else os.path.join(*parts)
    for candidate in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(os.path.join(root, candidate)):
            return candidate
    return None


def module_namespace(root: str, relative_path: str, cache: dict) -> set[str] | None:
    """Return the names a module defines, or None when it cannot be known."""
    if relative_path in cache:
        return cache[relative_path]
    names: set[str] = set()
    try:
        source = open(os.path.join(root, relative_path), encoding="utf-8", errors="ignore").read()
        tree = ast.parse(source)
    except (OSError, SyntaxError):
        cache[relative_path] = None
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    cache[relative_path] = None
                    return None
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    if "__getattr__" in names:
        cache[relative_path] = None
        return None
    cache[relative_path] = names
    return names


def missing_attributes(root: str):
    """Return ``({path: [(line, alias, attribute, module), ...]}, unparseable)``.

    A file that does not parse is returned in ``unparseable`` rather than skipped.
    """
    cache: dict[str, set[str] | None] = {}
    findings: dict[str, list[tuple[int, str, str, str]]] = {}
    unparseable: list[tuple[str, str]] = []
    listing = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True)
    for relative_path in sorted(p for p in listing.stdout.split() if p.endswith(".py")):
        path = os.path.join(root, relative_path)
        if not os.path.isfile(path):
            continue
        try:
            tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
        except SyntaxError as exc:
            unparseable.append((relative_path, str(exc)))
            continue
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname and alias.name.split(".")[0] in FIRST_PARTY_ROOTS:
                        aliases[alias.asname] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                if node.module.split(".")[0] in FIRST_PARTY_ROOTS:
                    for alias in node.names:
                        dotted = f"{node.module}.{alias.name}"
                        if module_file(root, dotted):
                            aliases[alias.asname or alias.name] = dotted
        if not aliases:
            continue
        sites = set()
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
                continue
            dotted = aliases.get(node.value.id)
            if not dotted:
                continue
            target = module_file(root, dotted)
            if not target:
                continue
            namespace = module_namespace(root, target, cache)
            if namespace is None or node.attr.startswith("__"):
                continue
            if node.attr not in namespace:
                sites.add((node.lineno, node.value.id, node.attr, dotted))
        if sites:
            findings[relative_path] = sorted(sites)
    return findings, sorted(set(unparseable))


def self_test() -> int:
    """Run the check on known-bad and known-good input and report whether it fires correctly."""
    import tempfile

    cases = (
        ("known-bad", "import scripts.target as target\nVALUE = target.GONE_CONSTANT\n", True),
        ("known-bad syntax error", "import scripts.target as target\nVALUE = target.(\n", True),
        ("known-good", "import scripts.target as target\nVALUE = target.PRESENT_CONSTANT\n", False),
    )
    failures = []
    for label, user_source, expect_hit in cases:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True)
            os.makedirs(os.path.join(tmp, "scripts"))
            open(os.path.join(tmp, "scripts", "__init__.py"), "w").close()
            open(os.path.join(tmp, "scripts", "target.py"), "w", encoding="utf-8").write(
                "PRESENT_CONSTANT = 1\n"
            )
            open(os.path.join(tmp, "user.py"), "w", encoding="utf-8").write(
                textwrap.dedent(user_source)
            )
            subprocess.run(["git", "add", "-A"], cwd=tmp, check=True)
            findings, unparseable = missing_attributes(tmp)
            hit = bool(findings or unparseable)
            status = "OK" if hit == expect_hit else "FAILED"
            if hit != expect_hit:
                failures.append(label)
            print(f"  {label}: expected {'a finding' if expect_hit else 'silence'} -> {status}")
    if failures:
        print("\nSELF-TEST FAILED: " + ", ".join(failures))
        return 1
    print(
        "\nSELF-TEST PASSED: the check fires on known-bad input, refuses a file it "
        "cannot parse, and is silent on known-good."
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
        default=os.getcwd(),
        help="Directory tree to scan.",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    findings, unparseable = missing_attributes(args.root)
    if unparseable:
        print("Files this check could not parse. Nothing in them was read.")
        for relative_path, reason in unparseable:
            print(f"  {relative_path} -- {reason}")
        print()
    print("Module-attribute access where the module defines no such attribute")
    if not findings:
        print("  none")
        return 1 if unparseable else 0
    total = 0
    for relative_path in sorted(findings):
        sites = findings[relative_path]
        total += len(sites)
        print(f"\n  {relative_path} -- {len(sites)} site(s)")
        for line, alias, attribute, dotted in sites[:8]:
            print(f"      :{line}  {alias}.{attribute}   ({dotted})")
        if len(sites) > 8:
            print(f"      ... {len(sites) - 8} more")
    print(f"\n{total} site(s) across {len(findings)} file(s)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
