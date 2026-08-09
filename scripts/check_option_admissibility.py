#!/usr/bin/env python3
"""Report selection values that resolve as names but are not selectable.

A constant can stay defined and exported after it leaves the registry that decides what may be selected, so every static check passes and the program then fails on its own argparse default.
Takes a path, defaulting to the working directory.

Three surfaces are checked: argparse choices= and default= on selection flags, against the option registries imported from the source tree; bare string literals from the retired vocabulary; and names exported by modular_pipeline that appear in no registry.
Retired literals are reported without failing the check, and some are legitimate, so each site warrants reading before it is changed.
The registries load with only the standard library and connectivity_controls present, so the check runs without the deep-learning stack.
Exits non-zero when a choices/default or an inadmissible export is reported.

python scripts/check_option_admissibility.py --self-test runs the check on known-bad input and proves it still fails there.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
import textwrap
import types

FLAG_FIELD = {
    "--feature-creation": "feature_creation",
    "--feature-alignment": "feature_alignment",
    "--graph-transformation": "graph_transformation",
    "--graph-learning": "graph_learning",
    "--graph-connectivity": "graph_connectivity",
}

# Values that no live constant defines, so they cannot be derived from the
# module and are listed here literally.
RETIRED_VALUES = frozenset({
    "svd_edge_only", "raw_plus_svd_features",
    "no_svd", "raw_svd_coordinates", "signnet", "spe",
    "neuron_features", "neuron_graph", "msgnn",
    "typed_heterograph",
})


def load_modular_pipeline(root: str):
    """Import the real option registries without the deep-learning stack."""
    src = os.path.join(root, "src")
    for name, relative in (("mi", "mi"), ("mi.graphs", "mi/graphs"),
                           ("mi.importance", "mi/importance")):
        module = types.ModuleType(name)
        module.__path__ = [os.path.join(src, *relative.split("/"))]
        sys.modules[name] = module
    for entry in (src, root):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    from mi.importance import modular_pipeline

    return modular_pipeline


def live_option_sets(modular_pipeline) -> dict[str, set[str]]:
    return {
        "feature_creation": {o.option_id for o in modular_pipeline._FEATURE_CREATION_OPTIONS},
        "feature_alignment": {o.option_id for o in modular_pipeline._FEATURE_ALIGNMENT_OPTIONS},
        "graph_transformation": {
            o.option_id for o in modular_pipeline._GRAPH_TRANSFORMATION_OPTIONS
        },
        "graph_learning": {o.option_id for o in modular_pipeline._GRAPH_LEARNING_OPTIONS},
        "graph_connectivity": {
            o.option_id for o in modular_pipeline._GRAPH_CONNECTIVITY_OPTIONS
        },
    }


def _literal_strings(node: ast.AST, modular_pipeline) -> list[str]:
    """Resolve a choices/default expression to the string values it carries."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        values: list[str] = []
        for element in node.elts:
            values.extend(_literal_strings(element, modular_pipeline))
        return values
    if isinstance(node, ast.Name):
        resolved = getattr(modular_pipeline, node.id, None)
        return [resolved] if isinstance(resolved, str) else []
    return []


def scan_source(root: str, modular_pipeline, live: dict[str, set[str]]):
    """Return (choices/default findings, retired-literal findings, unparseable files).

    A file that does not parse is returned as a finding rather than skipped.
    """
    flagged: list[tuple[str, int, str, str, str, tuple[str, ...]]] = []
    literals: list[tuple[str, int, str]] = []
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
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                field = FLAG_FIELD.get(node.args[0].value)
                if field:
                    for keyword in node.keywords:
                        if keyword.arg not in ("choices", "default"):
                            continue
                        for value in _literal_strings(keyword.value, modular_pipeline):
                            if value not in live[field]:
                                flagged.append((
                                    relative_path, node.lineno, node.args[0].value,
                                    keyword.arg, value, tuple(sorted(live[field])),
                                ))
            if isinstance(node, ast.Constant) and node.value in RETIRED_VALUES:
                literals.append((relative_path, node.lineno, node.value))
    return sorted(set(flagged)), sorted(set(literals)), sorted(set(unparseable))


def documented_constants(module_path: str) -> set[str]:
    """Return constants whose assignment carries an explanatory comment above it.

    A constant that stays declared while sitting outside the option registry --
    because persisted records still name its value -- carries a comment at its
    definition. Detection is by that comment, not by a name list, so an
    undocumented inadmissible export stays reportable as a defect.
    """
    try:
        lines = open(module_path, encoding="utf-8", errors="ignore").read().splitlines()
    except OSError:
        return set()
    documented: set[str] = set()
    for index, line in enumerate(lines):
        name, separator, _ = line.partition("=")
        if not separator or not name.strip().isidentifier():
            continue
        cursor = index - 1
        while cursor >= 0 and lines[cursor].lstrip().startswith("#"):
            documented.add(name.strip())
            cursor -= 1
    return documented


def inadmissible_exports(modular_pipeline, live: dict[str, set[str]]):
    """Return (undocumented, documented) inadmissible exports."""
    every_live = set().union(*live.values())
    documented_names = documented_constants(getattr(modular_pipeline, "__file__", "") or "")
    undocumented, documented = [], []
    for name in getattr(modular_pipeline, "__all__", ()):
        value = getattr(modular_pipeline, name, None)
        if (
            isinstance(value, str)
            and value not in every_live
            and name.startswith(("FEATURE_", "GRAPH_", "SVD_"))
        ):
            target = documented if name in documented_names else undocumented
            target.append((name, value))
    return sorted(undocumented), sorted(documented)


def self_test() -> int:
    """Run the check on known-bad and known-good input and report whether it fires correctly."""
    import tempfile

    bad = textwrap.dedent(
        """
        parser.add_argument(
            "--feature-alignment",
            choices=("top_k_truncation", "feature_attention"),
            default="top_k_truncation",
        )
        """
    )
    good = textwrap.dedent(
        """
        parser.add_argument(
            "--feature-alignment",
            choices=("feature_attention",),
            default="feature_attention",
        )
        """
    )
    unparseable_source = "parser.add_argument(\n"
    failures = []
    cases = (
        ("known-bad", bad, True),
        ("known-bad syntax error", unparseable_source, True),
        ("known-good", good, False),
    )
    for label, source, expect_hit in cases:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True)
            path = os.path.join(tmp, "entry.py")
            open(path, "w", encoding="utf-8").write(source)
            subprocess.run(["git", "add", "entry.py"], cwd=tmp, check=True)
            live = {"feature_alignment": {"feature_attention"}}
            live.update({f: set() for f in FLAG_FIELD.values() if f != "feature_alignment"})
            flagged, _, unparseable = scan_source(tmp, types.SimpleNamespace(), live)
            hit = bool(flagged or unparseable)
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

    modular_pipeline = load_modular_pipeline(args.root)
    live = live_option_sets(modular_pipeline)
    flagged, literals, unparseable = scan_source(args.root, modular_pipeline, live)
    exports = inadmissible_exports(modular_pipeline, live)

    print("Admissibility: values that resolve as names but are not selectable\n")
    print("  Files this check could not parse. Nothing in them was read.")
    if not unparseable:
        print("     none")
    for relative_path, reason in unparseable:
        print(f"     {relative_path} -- {reason}")
    print()
    print("  argparse choices/default outside the live option set")
    if not flagged:
        print("     none")
    for relative_path, line, flag, keyword, value, admissible in flagged:
        print(f"     {relative_path}:{line}  {flag} {keyword}={value!r}")
        print(f"        admissible: {', '.join(admissible)}")

    print("\n  Retired string literals. This is not a defect list.")
    print("     Some are legitimate. Read each site before changing it.")
    by_file: dict[str, list[tuple[int, str]]] = {}
    for relative_path, line, value in literals:
        by_file.setdefault(relative_path, []).append((line, value))
    if not by_file:
        print("     none")
    for relative_path in sorted(by_file):
        rows = by_file[relative_path]
        values = sorted({value for _, value in rows})
        print(f"     {relative_path} -- {len(rows)} site(s): {', '.join(values)}")

    undocumented, documented = exports
    print("\n  Exported but in no live registry, and undocumented. This is a defect.")
    if not undocumented:
        print("     none")
    for name, value in undocumented:
        print(f"     {name} = {value!r}")
        print("        Restore it to an option registry, or record at its")
        print("        definition why it stays declared.")

    if documented:
        print("\n  Exported but in no live registry, and documented. This is expected.")
        print("     Each carries a comment at its definition recording why it stays")
        print("     declared: a persisted record still names its value.")
        for name, value in documented:
            print(f"     {name} = {value!r}")

    print(
        f"\nunparseable={len(unparseable)}  choices/default={len(flagged)}  "
        f"retired-literals={len(literals)}  "
        f"inadmissible-exports={len(undocumented)} undocumented "
        f"+ {len(documented)} documented"
    )
    return 1 if (unparseable or flagged or undocumented) else 0


if __name__ == "__main__":
    raise SystemExit(main())
