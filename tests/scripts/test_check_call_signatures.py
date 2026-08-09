"""The gate catches a parameter removed while callers keep passing it.

Half of these tests cover what the gate must not report.
A check that fires wrongly stops being read, so the silence cases carry as much weight
as the detections.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_call_signatures import ParseFailure, run


def _write(root: Path, relative: str, source: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def _keywords(root: Path) -> set[str]:
    return {finding.keyword for finding in run(root)}


def test_reports_a_keyword_the_callee_does_not_accept(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/mi/thing.py",
        "def build(*, alpha):\n    return alpha\n",
    )
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import build\n\nbuild(alpha=1, beta=2)\n",
    )

    findings = run(tmp_path)

    assert [finding.keyword for finding in findings] == ["beta"]
    assert findings[0].callee == "mi.thing.build"
    assert findings[0].lineno == 3


def test_accepts_every_declared_keyword(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/mi/thing.py",
        "def build(first, *, second=None, third=None):\n    return first\n",
    )
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import build\n\nbuild(first=1, second=2, third=3)\n",
    )

    assert run(tmp_path) == []


def test_ignores_a_callee_that_takes_kwargs(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/mi/thing.py",
        "def build(*, alpha, **rest):\n    return alpha\n",
    )
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import build\n\nbuild(alpha=1, anything=2)\n",
    )

    assert run(tmp_path) == []


def test_ignores_same_named_function_from_a_third_party_package(tmp_path: Path) -> None:
    """A local ``def write`` must not be used to judge ``ElementTree.write``."""
    _write(tmp_path, "src/mi/thing.py", "def write(path):\n    return path\n")
    _write(
        tmp_path,
        "scripts/caller.py",
        "from xml.etree import ElementTree\n\n"
        "ElementTree.ElementTree().write('f', encoding='utf-8')\n",
    )

    assert run(tmp_path) == []


def test_ignores_attribute_calls_on_arbitrary_objects(tmp_path: Path) -> None:
    """``module.parameters(recurse=True)`` is torch, not any local definition."""
    _write(tmp_path, "src/mi/thing.py", "def parameters():\n    return ()\n")
    _write(
        tmp_path,
        "scripts/caller.py",
        "def go(module):\n    return module.parameters(recurse=True)\n",
    )

    assert run(tmp_path) == []


def test_resolves_a_self_method_against_its_own_class(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/mi/thing.py",
        "class Encoder:\n"
        "    def encode(self, values, *, chunk_size=None):\n"
        "        return values\n\n"
        "    def run(self, values):\n"
        "        return self.encode(values, chunk_size=1, lifted=None)\n",
    )

    findings = run(tmp_path)

    assert [finding.keyword for finding in findings] == ["lifted"]
    assert findings[0].callee == "mi.thing.Encoder.encode"


def test_stays_silent_when_a_base_class_is_not_readable(tmp_path: Path) -> None:
    """An unseen base may define the method, so the checker must not guess."""
    _write(
        tmp_path,
        "src/mi/thing.py",
        "from torch import nn\n\n"
        "class Encoder(nn.Module):\n"
        "    def run(self, values):\n"
        "        return self.forward(values, unknown=1)\n",
    )

    assert run(tmp_path) == []


def test_resolves_an_inherited_method_defined_in_the_same_file(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/mi/thing.py",
        "class Base:\n"
        "    def encode(self, *, alpha=None):\n"
        "        return alpha\n\n"
        "class Child(Base):\n"
        "    def run(self):\n"
        "        return self.encode(alpha=1, beta=2)\n",
    )

    assert _keywords(tmp_path) == {"beta"}


def test_resolves_a_dataclass_constructor_to_its_fields(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/mi/thing.py",
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class Config:\n"
        "    alpha: int\n"
        "    beta: int = 2\n",
    )
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import Config\n\nConfig(alpha=1, gamma=3)\n",
    )

    assert _keywords(tmp_path) == {"gamma"}


def test_ignores_a_dataclass_with_a_base_class(tmp_path: Path) -> None:
    """Inherited fields are not visible here, so the field set is incomplete."""
    _write(
        tmp_path,
        "src/mi/thing.py",
        "from dataclasses import dataclass\n\n"
        "class Base:\n    pass\n\n"
        "@dataclass\n"
        "class Config(Base):\n"
        "    alpha: int = 1\n",
    )
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import Config\n\nConfig(alpha=1, inherited=2)\n",
    )

    assert run(tmp_path) == []


def test_resolves_a_class_constructor_through_its_init(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/mi/thing.py",
        "class Model:\n"
        "    def __init__(self, *, width):\n"
        "        self.width = width\n",
    )
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import Model\n\nModel(width=4, depth=2)\n",
    )

    assert _keywords(tmp_path) == {"depth"}


def test_ignores_a_decorated_callee(tmp_path: Path) -> None:
    """A decorator may replace the signature the caller reaches."""
    _write(
        tmp_path,
        "src/mi/thing.py",
        "import functools\n\n"
        "def wrap(fn):\n"
        "    @functools.wraps(fn)\n"
        "    def inner(**kwargs):\n"
        "        return fn()\n"
        "    return inner\n\n"
        "@wrap\n"
        "def build(*, alpha=None):\n"
        "    return alpha\n",
    )
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import build\n\nbuild(alpha=1, beta=2)\n",
    )

    assert run(tmp_path) == []


def test_ignores_a_module_that_star_imports(tmp_path: Path) -> None:
    _write(tmp_path, "src/mi/thing.py", "def build(*, alpha):\n    return alpha\n")
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import *\n\nbuild(alpha=1, beta=2)\n",
    )

    assert run(tmp_path) == []


def test_ignores_a_name_rebound_at_module_level(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/mi/thing.py",
        "def build(*, alpha):\n    return alpha\n\nbuild = None\n",
    )
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import build\n\nbuild(beta=2)\n",
    )

    assert run(tmp_path) == []


def test_skips_directories_that_are_not_repository_source(tmp_path: Path) -> None:
    _write(tmp_path, "src/mi/thing.py", "def build(*, alpha):\n    return alpha\n")
    _write(
        tmp_path,
        "submodules/upstream/caller.py",
        "from mi.thing import build\n\nbuild(alpha=1, beta=2)\n",
    )

    assert run(tmp_path) == []


def test_reports_every_offending_keyword_in_one_call(tmp_path: Path) -> None:
    _write(tmp_path, "src/mi/thing.py", "def build(*, alpha):\n    return alpha\n")
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import build\n\nbuild(alpha=1, beta=2, gamma=3)\n",
    )

    assert _keywords(tmp_path) == {"beta", "gamma"}


def test_ignores_double_star_unpacking(tmp_path: Path) -> None:
    _write(tmp_path, "src/mi/thing.py", "def build(*, alpha):\n    return alpha\n")
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import build\n\npayload = {}\nbuild(**payload)\n",
    )

    assert run(tmp_path) == []


def test_reports_a_file_it_cannot_parse_and_still_checks_the_rest(
    tmp_path: Path,
) -> None:
    """One unreadable file is reported, and does not stop the rest of the scan.

    The file contributes no signatures and receives no checks, so dropping it
    quietly would leave a whole file outside the gate while the gate still
    reported success.
    """
    _write(tmp_path, "src/mi/broken.py", "def (:\n")
    _write(tmp_path, "src/mi/thing.py", "def build(*, alpha):\n    return alpha\n")
    _write(
        tmp_path,
        "scripts/caller.py",
        "from mi.thing import build\n\nbuild(beta=2)\n",
    )

    findings = run(tmp_path)
    parse_failures = [f for f in findings if isinstance(f, ParseFailure)]

    assert [finding.path.name for finding in parse_failures] == ["broken.py"]
    assert {
        finding.keyword
        for finding in findings
        if not isinstance(finding, ParseFailure)
    } == {"beta"}


@pytest.mark.parametrize("relative", ["src/mi/pkg/__init__.py", "config/thing.py"])
def test_resolves_across_package_layouts(tmp_path: Path, relative: str) -> None:
    module = "mi.pkg" if relative.startswith("src") else "config.thing"
    _write(tmp_path, relative, "def build(*, alpha):\n    return alpha\n")
    _write(
        tmp_path,
        "scripts/caller.py",
        f"from {module} import build\n\nbuild(beta=2)\n",
    )

    assert _keywords(tmp_path) == {"beta"}
