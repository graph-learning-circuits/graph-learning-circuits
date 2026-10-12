from pathlib import Path

import pytest

from mi.utils import paths


@pytest.fixture(autouse=True)
def isolate_roots(monkeypatch, tmp_path):
    for variable in (
        "MI_DATA_ROOT",
        "MI_CACHE_ROOT",
        "MI_RESULT_ROOT",
        "MI_OUTPUT_ROOT",
        "MI_ALLOW_HOME_OUTPUT_DIR",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(paths, "get_repo_root", lambda: tmp_path / "repo")
    paths.get_data_dir.cache_clear()
    yield
    paths.get_data_dir.cache_clear()


@pytest.mark.parametrize("explicit", [False, True])
def test_data_root(monkeypatch, tmp_path, explicit):
    expected = tmp_path / "repo" / ".local-data" / "mi"
    if explicit:
        expected = tmp_path / "inputs"
        monkeypatch.setenv("MI_DATA_ROOT", str(expected))
    assert paths.get_data_dir() == expected.resolve()
    assert expected.is_dir()


@pytest.mark.parametrize(
    "accessor,name",
    [
        (paths.get_interpbench_dir, "interpbench"),
        (paths.get_additional_tracrbench_dir, "additional_tracrbench"),
        (paths.get_cache_dir, "cache"),
        (paths.get_output_dir, "output"),
    ],
)
def test_default_subdirectory(accessor, name):
    result = accessor()
    assert result == paths.get_data_dir() / name
    assert result.is_dir()


@pytest.mark.parametrize(
    "variable,accessor",
    [
        ("MI_CACHE_ROOT", paths.get_cache_dir),
        ("MI_OUTPUT_ROOT", paths.get_output_dir),
        ("MI_RESULT_ROOT", paths.get_result_dir),
    ],
)
def test_configured_roots_are_independent(monkeypatch, tmp_path, variable, accessor):
    expected = tmp_path / variable
    monkeypatch.setenv(variable, str(expected))
    assert accessor() == expected.resolve()
    assert expected.is_dir()
    assert not (tmp_path / "repo" / ".local-data").exists()


def test_result_root_defaults_to_working_output(monkeypatch, tmp_path):
    expected = tmp_path / "working"
    monkeypatch.setenv("MI_OUTPUT_ROOT", str(expected))
    assert paths.get_result_dir() == expected.resolve()


@pytest.mark.parametrize(
    "configured,explicit_output,allow,target,accepted",
    [
        (False, False, False, "home", True),
        (True, False, False, "home", False),
        (True, False, False, "external", True),
        (True, True, False, "configured-output", True),
        (True, True, False, "home", False),
        (True, False, True, "home", True),
    ],
)
def test_output_directory_guard(
    monkeypatch, tmp_path, configured, explicit_output, allow, target, accepted
):
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    if configured:
        monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "inputs"))
    if explicit_output:
        monkeypatch.setenv("MI_OUTPUT_ROOT", str(home / "working"))
    if allow:
        monkeypatch.setenv("MI_ALLOW_HOME_OUTPUT_DIR", "1")
    output = {
        "home": home / "run",
        "external": tmp_path / "outputs",
        "configured-output": home / "working" / "run",
    }[target]
    if accepted:
        assert (
            paths.ensure_output_dir_allowed(output, surface="test") == output.resolve()
        )
    else:
        with pytest.raises(ValueError, match="home directory"):
            paths.ensure_output_dir_allowed(output, surface="test")
