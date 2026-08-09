"""The undefined-name check, covered on both what it reports and what it does not.

The check reads every file in the repository, so one class of false positive buries the
real findings.
Scope handling is where that risk lives, and most of the cases below are ordinary code
that must produce nothing at all.
"""

from __future__ import annotations

from pathlib import Path

from scripts.check_undefined_names import ParseFailure, check_file, run


def _write(root: Path, relative: str, source: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def _names(path: Path) -> set[str]:
    findings, _ = check_file(path)
    return {finding.name for finding in findings}


def test_reports_a_name_used_in_a_function_but_never_imported(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "def go(value):\n    return validate(value)\n",
    )

    findings, skipped = check_file(path)

    assert skipped is None
    assert [finding.name for finding in findings] == ["validate"]
    assert findings[0].scope == "go"


def test_accepts_a_name_that_is_imported(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "from other import validate\n\ndef go(value):\n    return validate(value)\n",
    )

    assert _names(path) == set()


def test_accepts_a_name_defined_later_in_the_module(tmp_path: Path) -> None:
    """Call order does not matter; the binding exists at module level."""
    path = _write(
        tmp_path,
        "thing.py",
        "def go(value):\n    return validate(value)\n\n"
        "def validate(value):\n    return value\n",
    )

    assert _names(path) == set()


def test_does_not_mistake_a_local_for_a_missing_global(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "def go():\n    total = 1\n    return total\n",
    )

    assert _names(path) == set()


def test_does_not_mistake_a_parameter_for_a_missing_global(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "def go(alpha, *args, beta=None, **kwargs):\n"
        "    return alpha, args, beta, kwargs\n",
    )

    assert _names(path) == set()


def test_does_not_mistake_a_closure_variable_for_a_missing_global(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "def outer():\n"
        "    captured = 1\n"
        "    def inner():\n"
        "        return captured\n"
        "    return inner\n",
    )

    assert _names(path) == set()


def test_does_not_mistake_a_comprehension_variable_for_a_missing_global(
    tmp_path: Path,
) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "def go(values):\n    return [item * 2 for item in values]\n",
    )

    assert _names(path) == set()


def test_accepts_builtins(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "def go(values):\n    return sorted(len(v) for v in values)\n",
    )

    assert _names(path) == set()


def test_accepts_implicit_module_globals(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "def describe():\n    return __file__, __name__\n",
    )

    assert _names(path) == set()


def test_reports_an_annotation_only_use_of_a_missing_type(tmp_path: Path) -> None:
    """The lazy-annotation case: this never raises at import or at call."""
    path = _write(
        tmp_path,
        "thing.py",
        "from __future__ import annotations\n\n"
        "def go(payload: MissingPayload | None = None):\n"
        "    return payload\n",
    )

    assert _names(path) == {"MissingPayload"}


def test_accepts_a_class_attribute_reference(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "class Holder:\n"
        "    width = 4\n\n"
        "    def area(self):\n"
        "        return self.width * self.width\n",
    )

    assert _names(path) == set()


def test_accepts_a_global_declared_and_assigned_in_a_function(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "counter = 0\n\n"
        "def bump():\n"
        "    global counter\n"
        "    counter += 1\n"
        "    return counter\n",
    )

    assert _names(path) == set()


def test_skips_a_module_that_star_imports(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "thing.py",
        "from other import *\n\ndef go(value):\n    return validate(value)\n",
    )

    findings, skipped = check_file(path)

    assert findings == []
    assert skipped is not None
    assert "star import" in skipped.reason


def test_reports_a_file_it_cannot_parse(tmp_path: Path) -> None:
    """A file that does not parse is a finding, never a silent skip.

    Every rule this script enforces is skipped for such a file, so reporting it
    and then exiting zero would certify source nobody read.
    """
    path = _write(tmp_path, "broken.py", "def (:\n")

    findings, skipped = check_file(path)

    assert skipped is None
    assert [type(finding) for finding in findings] == [ParseFailure]
    assert "invalid syntax" in findings[0].reason


def test_run_reports_across_the_tree_and_skips_excluded_directories(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "src/mi/thing.py", "def go():\n    return missing_helper()\n")
    _write(
        tmp_path,
        "submodules/upstream/vendored.py",
        "def go():\n    return also_missing()\n",
    )

    findings, _ = run(tmp_path)

    assert [finding.name for finding in findings] == ["missing_helper"]


def test_run_is_clean_on_a_tree_with_nothing_wrong(tmp_path: Path) -> None:
    _write(tmp_path, "src/mi/thing.py", "def go(value):\n    return int(value)\n")

    findings, skipped = run(tmp_path)

    assert findings == []
    assert skipped == []
