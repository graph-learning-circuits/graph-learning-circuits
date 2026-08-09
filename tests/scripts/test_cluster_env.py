from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest


def _cluster_env_text() -> str:
    return Path("scripts/cluster_env.sh").read_text()


def _bash_executable() -> str:
    if os.name == "nt":
        for candidate in (
            Path("C:/Program Files/Git/bin/bash.exe"),
            Path("C:/Program Files/Git/usr/bin/bash.exe"),
        ):
            if candidate.is_file():
                return str(candidate)
    executable = shutil.which("bash")
    if executable is None:
        pytest.skip("bash is required to execute cluster_env.sh")
    return executable


def _bash_path(path: Path) -> str:
    resolved = path.resolve()
    if os.name != "nt":
        return str(resolved)
    drive = resolved.drive.removesuffix(":").lower()
    return f"/{drive}{resolved.as_posix()[2:]}"


def _cluster_env_environment(tmp_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    roots = {
        "project": _bash_path(Path.cwd()),
        "data": _bash_path(tmp_path / "data"),
        "persistent": _bash_path(tmp_path / "persistent"),
        "scratch": _bash_path(tmp_path / "scheduler-scratch"),
    }
    for name in ("data", "persistent", "scratch"):
        (tmp_path / Path(roots[name]).name).mkdir(parents=True, exist_ok=True)
    conda_sh = tmp_path / "conda.sh"
    conda_sh.write_text(
        "conda() {\n"
        "  if [ \"$1\" = activate ]; then\n"
        "    export CONDA_PREFIX=/fake/conda\n"
        "    return 0\n"
        "  fi\n"
        "  return 1\n"
        "}\n",
        encoding="utf-8",
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("MI_")
    }
    environment.update(
        {
            "CONDA_SH": _bash_path(conda_sh),
            "PROJECT_ROOT": roots["project"],
            "MI_DATA_ROOT": roots["data"],
            "MI_OUTPUT_ROOT": f'{roots["persistent"]}/output',
            "MI_PERSISTENT_ROOT": roots["persistent"],
            "MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE": "JOB_SCRATCH",
            "JOB_SCRATCH": roots["scratch"],
            "SLURM_JOB_ID": "123",
            "SLURM_ARRAY_TASK_ID": "4",
        }
    )
    return environment, roots


def _run_cluster_env(
    environment: dict[str, str],
    command: str,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [_bash_executable(), "-c", command],
        cwd=Path.cwd(),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cluster_env_unsets_transformers_cache() -> None:
    text = _cluster_env_text()
    assert "unset TRANSFORMERS_CACHE" in text
    assert "export TRANSFORMERS_CACHE" not in text


def test_cluster_env_exports_hf_home_and_hub_cache() -> None:
    text = _cluster_env_text()
    assert 'export HF_HOME="' in text or 'export HF_HOME=' in text
    assert 'export HF_HUB_CACHE="' in text or 'export HF_HUB_CACHE=' in text


def test_cluster_env_keeps_reusable_caches_with_persistent_data() -> None:
    text = _cluster_env_text()

    assert 'MI_CACHE_ROOT="${MI_CACHE_ROOT:-${MI_DATA_ROOT}/cache}"' in text
    assert 'export HF_HOME="${MI_CACHE_ROOT}/huggingface"' in text
    assert 'export HF_DATASETS_CACHE="${HF_HOME}/datasets"' in text
    assert 'export TORCH_HOME="${MI_CACHE_ROOT}/torch"' in text
    assert 'export WANDB_DIR="${MI_CACHE_ROOT}/wandb"' in text
    assert '${MI_SCRATCH_ROOT}/cache' not in text


def test_cluster_env_uses_only_attempt_local_process_and_compiler_caches() -> None:
    text = _cluster_env_text()

    assert 'export TMPDIR="${MI_SCRATCH_ROOT}/tmp"' in text
    assert 'export XDG_CACHE_HOME="${MI_SCRATCH_ROOT}/xdg"' in text
    assert 'export TRITON_CACHE_DIR="${MI_SCRATCH_ROOT}/triton"' in text
    assert (
        'export TORCHINDUCTOR_CACHE_DIR="${MI_SCRATCH_ROOT}/torchinductor"'
        in text
    )
    assert 'export JAX_COMPILATION_CACHE_DIR="${MI_SCRATCH_ROOT}/jax"' in text
    assert 'export CUDA_CACHE_PATH="${MI_SCRATCH_ROOT}/cuda"' in text


def test_cluster_env_scratch_binding_is_profile_named_or_isolated_fallback() -> None:
    text = _cluster_env_text()

    assert "MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE" in text
    assert 'MI_SCRATCH_ROOT="${!_mi_scratch_variable:-}"' in text
    assert (
        'MI_SCRATCH_ROOT="/tmp/mi-job-'
        '${SLURM_JOB_ID}${_mi_task_suffix}"'
        in text
    )
    assert '${TMPDIR:-/tmp}' not in text
    assert "job scratch must not overlap persistent storage" in text
    assert "job scratch must use a filesystem distinct" in text
    assert "MI_SCRATCH_ROOT cannot override authenticated job scratch" in text


def test_cluster_env_binds_scheduler_scratch_and_persistent_caches(tmp_path) -> None:
    environment, roots = _cluster_env_environment(tmp_path)
    command = (
        "stat() {\n"
        "  case \"${!#}\" in\n"
        "    *scheduler-scratch) printf '%s\\n' 11 ;;\n"
        "    *) printf '%s\\n' 22 ;;\n"
        "  esac\n"
        "}\n"
        'source "$PROJECT_ROOT/scripts/cluster_env.sh" || exit $?\n'
        "printf '%s\\n' \"$MI_SCRATCH_ROOT\" \"$MI_CACHE_ROOT\" "
        '"$TMPDIR" "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR"\n'
    )

    result = _run_cluster_env(environment, command)

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        roots["scratch"],
        f'{roots["data"]}/cache',
        f'{roots["scratch"]}/tmp',
        f'{roots["data"]}/cache/huggingface',
        f'{roots["scratch"]}/torchinductor',
    ]


def test_cluster_env_uses_isolated_fallback_without_scratch_override(
    tmp_path: Path,
) -> None:
    if os.name == "nt":
        pytest.skip("POSIX ownership checks require a Linux filesystem")
    environment, roots = _cluster_env_environment(tmp_path)
    del environment["MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE"]
    del environment["JOB_SCRATCH"]
    environment["USER"] = "pytest/../../../shared"
    environment["SLURM_JOB_ID"] = str(
        os.getpid() * 1_000_000 + tmp_path.stat().st_ino % 1_000_000
    )
    scratch_root = Path("/tmp") / (
        f'mi-job-{environment["SLURM_JOB_ID"]}-4'
    )
    assert not scratch_root.exists()
    command = (
        "stat() {\n"
        "  if [ \"$2\" != %d ]; then command stat \"$@\"; return; fi\n"
        "  case \"${!#}\" in\n"
        f"    {scratch_root}) printf '%s\\n' 11 ;;\n"
        "    *) printf '%s\\n' 22 ;;\n"
        "  esac\n"
        "}\n"
        'source "$PROJECT_ROOT/scripts/cluster_env.sh" || exit $?\n'
        "printf '%s\\n' \"$MI_SCRATCH_ROOT\" \"$TMPDIR\" \"$MI_CACHE_ROOT\"\n"
    )

    try:
        result = _run_cluster_env(environment, command)
    finally:
        if scratch_root.is_dir() and not scratch_root.is_symlink():
            shutil.rmtree(scratch_root)

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        str(scratch_root),
        f"{scratch_root}/tmp",
        f'{roots["data"]}/cache',
    ]


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics required")
def test_cluster_env_rejects_symlinked_fallback_scratch(tmp_path: Path) -> None:
    environment, _roots = _cluster_env_environment(tmp_path)
    del environment["MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE"]
    del environment["JOB_SCRATCH"]
    del environment["SLURM_ARRAY_TASK_ID"]
    environment["SLURM_JOB_ID"] = str(
        os.getpid() * 1_000_000 + tmp_path.stat().st_ino % 1_000_000
    )
    scratch_root = Path("/tmp") / f'mi-job-{environment["SLURM_JOB_ID"]}'
    redirect = tmp_path / "redirect"
    redirect.mkdir()
    assert not scratch_root.exists()
    scratch_root.symlink_to(redirect, target_is_directory=True)

    try:
        result = _run_cluster_env(
            environment,
            'source "$PROJECT_ROOT/scripts/cluster_env.sh"',
        )
    finally:
        scratch_root.unlink(missing_ok=True)

    assert result.returncode != 0
    assert "fallback job scratch must not be a symbolic link" in result.stderr


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("SLURM_JOB_ID", "123/shared"),
        ("SLURM_ARRAY_TASK_ID", "4/shared"),
    ],
)
def test_cluster_env_rejects_non_numeric_slurm_identity(
    tmp_path: Path,
    variable: str,
    value: str,
) -> None:
    environment, _roots = _cluster_env_environment(tmp_path)
    environment[variable] = value

    result = _run_cluster_env(
        environment,
        'source "$PROJECT_ROOT/scripts/cluster_env.sh"',
    )

    assert result.returncode != 0
    assert f"{variable} must be numeric" in result.stderr


def test_cluster_env_rejects_scratch_under_persistent_storage(tmp_path) -> None:
    environment, roots = _cluster_env_environment(tmp_path)
    shared_scratch = tmp_path / "persistent" / "scratch" / "job-123"
    shared_scratch.mkdir(parents=True)
    environment["JOB_SCRATCH"] = _bash_path(shared_scratch)

    result = _run_cluster_env(
        environment,
        'source "$PROJECT_ROOT/scripts/cluster_env.sh"',
    )

    assert result.returncode != 0
    assert "job scratch must not overlap persistent storage" in result.stderr


def test_cluster_env_rejects_scratch_on_persistent_filesystem(tmp_path) -> None:
    environment, _roots = _cluster_env_environment(tmp_path)

    result = _run_cluster_env(
        environment,
        'source "$PROJECT_ROOT/scripts/cluster_env.sh"',
    )

    assert result.returncode != 0
    assert "job scratch must use a filesystem distinct" in result.stderr


def test_cluster_env_disables_xla_gpu_preallocation() -> None:
    text = _cluster_env_text()
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" in text
    assert "false" in text


def test_cluster_env_adds_official_interpbench_dependency_submodules() -> None:
    text = _cluster_env_text()
    assert "submodules/acdc" in text
    assert "submodules/iit" in text


def test_official_runtime_overlay_stays_out_of_canonical_environment() -> None:
    environment_lines = {
        line.strip() for line in Path("environment.yml").read_text().splitlines()
    }
    overlay = Path(
        "requirements/official-interpbench-runtime-overlay.txt"
    ).read_text()

    assert "- huggingface-hub==0.26.3" in environment_lines
    assert "- typeguard==4.4.1" in environment_lines
    assert not any(line.startswith("- torchtyping") for line in environment_lines)
    assert "huggingface-hub" not in overlay
    assert "torchtyping==0.1.5" in overlay
    assert "typeguard==2.13.3" in overlay


def test_canonical_environment_pins_compatible_tracr_jax_stack() -> None:
    environment_lines = {
        line.strip() for line in Path("environment.yml").read_text().splitlines()
    }

    assert "- dm-haiku==0.0.16" in environment_lines
    assert "- jax[cuda13]==0.10.2" in environment_lines
