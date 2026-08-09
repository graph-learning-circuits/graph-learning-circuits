import os
from pathlib import Path

import pytest

import mi.utils.paths as path_utils
from mi.utils.paths import (
    get_additional_tracrbench_cases_dir,
    get_additional_tracrbench_dir,
    get_additional_tracrbench_validation_manifest_path,
    get_repo_root,
    get_data_dir,
    has_explicit_data_dir,
    get_hf_cache_dir,
    get_interpbench_dir,
    get_models_dir,
    get_cache_dir,
    get_output_dir,
    get_scratch_dir,
    get_tracrbench_dir,
    ensure_output_dir_allowed,
    ensure_hf_env_vars,
)


@pytest.fixture(autouse=True)
def _isolate_runtime_root_environment(monkeypatch):
    for variable in (
        "MI_DATA_ROOT",
        "DATA_ROOT",
        "MI_OUTPUT_ROOT",
        "MI_CACHE_ROOT",
        "MI_SCRATCH_ROOT",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_DATASETS_CACHE",
    ):
        monkeypatch.delenv(variable, raising=False)
    path_utils.get_data_dir.cache_clear()
    yield
    path_utils.get_data_dir.cache_clear()


class TestGetRepoRoot:

    def test_returns_path(self):
        root = get_repo_root()
        assert isinstance(root, Path)

    def test_contains_repo_sentinel(self):
        root = get_repo_root()
        assert any(
            (root / sentinel).exists() for sentinel in path_utils.REPO_ROOT_SENTINELS
        )

    def test_contains_src_directory(self):
        root = get_repo_root()
        assert (root / "src").is_dir()

    @pytest.mark.parametrize("sentinel", path_utils.REPO_ROOT_SENTINELS)
    def test_any_sentinel_alone_resolves_the_root(self, tmp_path, sentinel):
        (tmp_path / sentinel).touch()
        nested = tmp_path / "src" / "mi" / "utils"
        nested.mkdir(parents=True)

        assert path_utils._find_repo_root(nested / "paths.py") == tmp_path

    def test_extracted_archive_resolves_on_gitmodules_alone(self, tmp_path):
        """An unpacked release carries submodule pointers and nothing else.

        The archive excludes .git and .data_dir is untracked, so .gitmodules is
        the only sentinel an extracted archive has.
        """
        (tmp_path / ".gitmodules").write_text("[submodule \"submodules/tracrbench\"]\n")
        nested = tmp_path / "src" / "mi" / "utils"
        nested.mkdir(parents=True)
        assert not (tmp_path / ".git").exists()
        assert not (tmp_path / ".data_dir").exists()

        assert path_utils._find_repo_root(nested / "paths.py") == tmp_path

    def test_directory_without_any_sentinel_raises(self, tmp_path):
        nested = tmp_path / "src" / "mi" / "utils"
        nested.mkdir(parents=True)

        with pytest.raises(FileNotFoundError, match="Could not find repository root"):
            path_utils._find_repo_root(nested / "paths.py")

    def test_nearest_sentinel_wins_over_a_higher_one(self, tmp_path):
        (tmp_path / ".git").touch()
        inner = tmp_path / "extracted"
        inner.mkdir()
        (inner / ".gitmodules").touch()
        nested = inner / "src" / "mi" / "utils"
        nested.mkdir(parents=True)

        assert path_utils._find_repo_root(nested / "paths.py") == inner


class TestGetDataDir:

    def test_returns_path(self):
        data_dir = get_data_dir()
        assert isinstance(data_dir, Path)

    def test_directory_exists(self):
        data_dir = get_data_dir()
        assert data_dir.exists()
        assert data_dir.is_dir()

    def test_is_absolute_path(self):
        data_dir = get_data_dir()
        assert data_dir.is_absolute()

    def test_uses_repo_local_fallback_without_explicit_data_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: tmp_path)
        path_utils.get_data_dir.cache_clear()
        try:
            data_dir = path_utils.get_data_dir()
            assert data_dir == (tmp_path / ".local-data" / "mi").resolve()
            assert data_dir.exists()
            assert not path_utils.has_explicit_data_dir()
        finally:
            path_utils.get_data_dir.cache_clear()

    def test_uses_configured_data_dir_when_present(self, tmp_path, monkeypatch):
        explicit_data_dir = tmp_path / "external" / "mi"
        (tmp_path / ".data_dir").write_text(str(explicit_data_dir), encoding="utf-8")
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: tmp_path)
        path_utils.get_data_dir.cache_clear()
        try:
            data_dir = path_utils.get_data_dir()
            assert data_dir == explicit_data_dir.resolve()
            assert data_dir.exists()
            assert path_utils.has_explicit_data_dir()
        finally:
            path_utils.get_data_dir.cache_clear()

    def test_environment_data_root_overrides_legacy_file(self, tmp_path, monkeypatch):
        file_root = tmp_path / "file-root"
        env_root = tmp_path / "env-root"
        (tmp_path / ".data_dir").write_text(str(file_root), encoding="utf-8")
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: tmp_path)
        monkeypatch.setenv("MI_DATA_ROOT", str(env_root))
        path_utils.get_data_dir.cache_clear()
        try:
            assert path_utils.get_data_dir() == env_root.resolve()
            assert path_utils.has_explicit_data_dir()
        finally:
            path_utils.get_data_dir.cache_clear()

    def test_legacy_data_root_environment_remains_compatible(
        self,
        tmp_path,
        monkeypatch,
    ):
        legacy_root = tmp_path / "legacy-root"
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: tmp_path)
        monkeypatch.delenv("MI_DATA_ROOT", raising=False)
        monkeypatch.setenv("DATA_ROOT", str(legacy_root))
        path_utils.get_data_dir.cache_clear()
        try:
            assert path_utils.get_data_dir() == legacy_root.resolve()
        finally:
            path_utils.get_data_dir.cache_clear()


class TestGetHfCacheDir:

    def test_returns_path(self):
        hf_cache = get_hf_cache_dir()
        assert isinstance(hf_cache, Path)

    def test_is_at_parent_level(self):
        if not has_explicit_data_dir():
            pytest.skip("Requires an explicit .data_dir.")
        data_dir = get_data_dir()
        hf_cache = get_hf_cache_dir()
        assert hf_cache.parent.parent == data_dir.parent

    def test_ends_with_huggingface(self):
        hf_cache = get_hf_cache_dir()
        assert hf_cache.name == "huggingface"

    def test_uses_home_cache_without_explicit_data_dir(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_HOME", raising=False)
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: tmp_path)
        # Path.home() reads HOME on POSIX but USERPROFILE on Windows.
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
        path_utils.get_data_dir.cache_clear()
        try:
            hf_cache = path_utils.get_hf_cache_dir()
            assert hf_cache == tmp_path / "home" / ".cache" / "huggingface"
        finally:
            path_utils.get_data_dir.cache_clear()

    def test_hf_home_env_wins(self, tmp_path, monkeypatch):
        configured_hf_home = tmp_path / "custom-hf"
        monkeypatch.setenv("HF_HOME", str(configured_hf_home))
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: tmp_path)
        path_utils.get_data_dir.cache_clear()
        try:
            assert path_utils.get_hf_cache_dir() == configured_hf_home.resolve()
        finally:
            path_utils.get_data_dir.cache_clear()


class TestGetInterpbenchDir:

    def test_returns_path(self):
        interpbench_dir = get_interpbench_dir()
        assert isinstance(interpbench_dir, Path)

    def test_is_inside_data_dir(self):
        data_dir = get_data_dir()
        interpbench_dir = get_interpbench_dir()
        assert interpbench_dir.parent == data_dir

    def test_directory_created(self):
        interpbench_dir = get_interpbench_dir()
        assert interpbench_dir.exists()


class TestGetAdditionalTracrbenchDir:

    def test_returns_path(self):
        additional_dir = get_additional_tracrbench_dir()
        assert isinstance(additional_dir, Path)

    def test_is_inside_data_dir(self):
        data_dir = get_data_dir()
        additional_dir = get_additional_tracrbench_dir()
        assert additional_dir.parent == data_dir

    def test_directory_created(self):
        additional_dir = get_additional_tracrbench_dir()
        assert additional_dir.exists()


class TestGetAdditionalTracrbenchCasesDir:

    def test_returns_path(self):
        cases_dir = get_additional_tracrbench_cases_dir()
        assert isinstance(cases_dir, Path)

    def test_is_inside_data_dir(self):
        data_dir = get_data_dir()
        cases_dir = get_additional_tracrbench_cases_dir()
        assert cases_dir.parent == data_dir

    def test_directory_created(self):
        cases_dir = get_additional_tracrbench_cases_dir()
        assert cases_dir.exists()


class TestGetAdditionalTracrbenchValidationManifestPath:

    def test_returns_path(self):
        manifest_path = get_additional_tracrbench_validation_manifest_path()
        assert isinstance(manifest_path, Path)

    def test_is_inside_data_dir(self):
        data_dir = get_data_dir()
        manifest_path = get_additional_tracrbench_validation_manifest_path()
        assert manifest_path.parent == data_dir

    def test_uses_json_filename(self):
        manifest_path = get_additional_tracrbench_validation_manifest_path()
        assert manifest_path.name == "additional_tracrbench_validation.json"


class TestGetTracrbenchDir:

    def test_returns_repo_submodule_path(self):
        tracrbench_dir = get_tracrbench_dir()
        assert isinstance(tracrbench_dir, Path)
        assert tracrbench_dir == get_repo_root() / "submodules" / "tracrbench"


class TestGetModelsDir:

    def test_is_inside_data_dir(self):
        data_dir = get_data_dir()
        models_dir = get_models_dir()
        assert models_dir.parent == data_dir


class TestGetCacheDir:

    def test_is_inside_data_dir(self):
        data_dir = get_data_dir()
        cache_dir = get_cache_dir()
        assert cache_dir.parent == data_dir

    def test_explicit_cache_root_is_independent(self, tmp_path, monkeypatch):
        cache_root = tmp_path / "scratch" / "cache"
        monkeypatch.setenv("MI_CACHE_ROOT", str(cache_root))
        assert path_utils.get_cache_dir() == cache_root.resolve()


class TestGetOutputDir:

    def test_is_inside_data_dir(self):
        data_dir = get_data_dir()
        output_dir = get_output_dir()
        assert output_dir.parent == data_dir

    def test_explicit_output_root_is_independent(self, tmp_path, monkeypatch):
        output_root = tmp_path / "persistent-results"
        monkeypatch.setenv("MI_OUTPUT_ROOT", str(output_root))
        assert path_utils.get_output_dir() == output_root.resolve()


class TestGetScratchDir:
    def test_explicit_scratch_root_is_independent(self, tmp_path, monkeypatch):
        scratch_root = tmp_path / "job-scratch"
        monkeypatch.setenv("MI_SCRATCH_ROOT", str(scratch_root))
        assert get_scratch_dir() == scratch_root.resolve()


class TestEnsureOutputDirAllowed:

    def test_allows_home_output_without_explicit_data_dir(self, tmp_path, monkeypatch):
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        home_root = tmp_path / "home"
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: repo_root)
        monkeypatch.setattr(Path, "home", lambda: home_root)

        try:
            output_dir = ensure_output_dir_allowed(
                home_root / "run",
                surface="test",
            )
            assert output_dir == (home_root / "run").resolve()
        finally:
            path_utils.get_data_dir.cache_clear()

    def test_rejects_home_output_with_explicit_data_dir(self, tmp_path, monkeypatch):
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        data_root = tmp_path / "data" / "mi"
        home_root = tmp_path / "home"
        (repo_root / ".data_dir").write_text(str(data_root), encoding="utf-8")
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: repo_root)
        monkeypatch.setattr(Path, "home", lambda: home_root)

        try:
            with pytest.raises(ValueError, match="home directory"):
                ensure_output_dir_allowed(home_root / "run", surface="test")
        finally:
            path_utils.get_data_dir.cache_clear()

    def test_allows_data_output_with_explicit_data_dir(self, tmp_path, monkeypatch):
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        data_root = tmp_path / "data" / "mi"
        home_root = tmp_path / "home"
        (repo_root / ".data_dir").write_text(str(data_root), encoding="utf-8")
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: repo_root)
        monkeypatch.setattr(Path, "home", lambda: home_root)

        try:
            output_dir = ensure_output_dir_allowed(
                data_root / "output" / "run",
                surface="test",
            )
            assert output_dir == (data_root / "output" / "run").resolve()
        finally:
            path_utils.get_data_dir.cache_clear()

    def test_env_override_allows_home_output_with_explicit_data_dir(
        self,
        tmp_path,
        monkeypatch,
    ):
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        data_root = tmp_path / "data" / "mi"
        home_root = tmp_path / "home"
        (repo_root / ".data_dir").write_text(str(data_root), encoding="utf-8")
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: repo_root)
        monkeypatch.setattr(Path, "home", lambda: home_root)
        monkeypatch.setenv("MI_ALLOW_HOME_OUTPUT_DIR", "1")

        try:
            output_dir = ensure_output_dir_allowed(
                home_root / "run",
                surface="test",
            )
            assert output_dir == (home_root / "run").resolve()
        finally:
            path_utils.get_data_dir.cache_clear()

    def test_explicit_output_root_allows_its_own_home_path(
        self,
        tmp_path,
        monkeypatch,
    ):
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        home_root = tmp_path / "home"
        output_root = home_root / "deliberate-results"
        monkeypatch.setattr(path_utils, "get_repo_root", lambda: repo_root)
        monkeypatch.setattr(Path, "home", lambda: home_root)
        monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "external-data"))
        monkeypatch.setenv("MI_OUTPUT_ROOT", str(output_root))
        path_utils.get_data_dir.cache_clear()
        try:
            assert ensure_output_dir_allowed(
                output_root / "run",
                surface="test",
            ) == (output_root / "run").resolve()
        finally:
            path_utils.get_data_dir.cache_clear()


class TestEnsureHfEnvVars:

    def test_sets_hf_home(self):
        # Clear any existing value
        old_value = os.environ.pop("HF_HOME", None)
        old_hub_value = os.environ.pop("HF_HUB_CACHE", None)
        try:
            ensure_hf_env_vars()
            assert "HF_HOME" in os.environ
            assert "HF_HUB_CACHE" in os.environ
            assert "huggingface" in os.environ["HF_HOME"]
        finally:
            if old_value:
                os.environ["HF_HOME"] = old_value
            else:
                os.environ.pop("HF_HOME", None)
            if old_hub_value:
                os.environ["HF_HUB_CACHE"] = old_hub_value
            else:
                os.environ.pop("HF_HUB_CACHE", None)

    def test_does_not_override_existing(self, tmp_path):
        old_value = os.environ.get("HF_HOME")
        old_hub_value = os.environ.get("HF_HUB_CACHE")
        custom_path = tmp_path / "custom" / "path"
        os.environ["HF_HOME"] = str(custom_path)
        try:
            ensure_hf_env_vars()
            assert os.environ["HF_HOME"] == str(custom_path)
        finally:
            if old_value:
                os.environ["HF_HOME"] = old_value
            else:
                os.environ.pop("HF_HOME", None)
            if old_hub_value:
                os.environ["HF_HUB_CACHE"] = old_hub_value
            else:
                os.environ.pop("HF_HUB_CACHE", None)
