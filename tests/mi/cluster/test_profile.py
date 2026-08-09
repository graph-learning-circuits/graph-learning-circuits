from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import mi.cluster as cluster_package
import mi.cluster.profile as profile_module

from mi.cluster.profile import (
    ClusterProfileError,
    _validate_cluster_profile_payload,
    load_cluster_profile,
    resolve_cluster_profile_path,
    slurm_duration_seconds,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_PROFILE_PATH = REPOSITORY_ROOT / "config" / "cluster_profile.example.json"
ACCOUNTED_EXAMPLE_PROFILE_PATH = (
    REPOSITORY_ROOT / "config" / "cluster_profile.accounted.example.json"
)


def _example_payload() -> dict:
    return json.loads(EXAMPLE_PROFILE_PATH.read_text(encoding="utf-8"))


def _validated(payload: dict, *, verify_bootstrap: bool = False):
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return _validate_cluster_profile_payload(
        payload,
        profile_path=Path("/profiles/site.json"),
        profile_sha256=hashlib.sha256(encoded).hexdigest(),
        verify_bootstrap=verify_bootstrap,
    )


def test_tracked_example_is_valid_and_site_neutral() -> None:
    profile = load_cluster_profile(
        EXAMPLE_PROFILE_PATH,
        repository_root=REPOSITORY_ROOT,
        verify_bootstrap=False,
    )

    assert profile.sha256 == hashlib.sha256(EXAMPLE_PROFILE_PATH.read_bytes()).hexdigest()
    assert profile.role("canary_gpu").gpu_count == 1
    assert profile.role("merge_cpu").gpu_count == 0
    assert profile.role("hpo_gpu").partition == "gpu_partition"
    assert profile.role("merge_cpu").partition == "cpu_partition"
    assert profile.environment.python_executable == "/opt/project/bin/python"
    assert profile.storage.data_root == "/shared/project/data"
    assert profile.storage.persistent_root == "/shared/project/runs"


def test_tracked_accounted_example_is_valid_and_uses_explicit_placeholders() -> None:
    profile = load_cluster_profile(
        ACCOUNTED_EXAMPLE_PROFILE_PATH,
        repository_root=REPOSITORY_ROOT,
        verify_bootstrap=False,
    )

    assert profile.environment.python_executable.startswith("/home/USERNAME/")
    assert profile.storage.data_root.startswith("/WORK_FILESYSTEM/PROJECT/")
    assert profile.storage.persistent_root.startswith("/WORK_FILESYSTEM/PROJECT/")
    assert profile.role("hpo_gpu").partition == (
        "GPU_ALTERNATE_BATCH_PARTITION,GPU_BATCH_PARTITION"
    )
    assert profile.role("hpo_gpu").cpus_per_task == 8
    assert profile.role("hpo_gpu").memory == "64G"
    assert profile.role("hpo_gpu").max_parallel_tasks == 120
    assert profile.role("hpo_gpu").array_chunk_size == 256
    assert profile.role("heldout_eval_gpu").partition == "GPU_BATCH_PARTITION"
    assert profile.role("heldout_eval_gpu").gpu_count == 1
    assert profile.role("heldout_eval_gpu").account == "PROJECT_ACCOUNT"
    expected_arguments = {
        "canary_gpu": [
            "--partition=GPU_DEVEL_PARTITION",
            "--account=PROJECT_ACCOUNT",
            "--cpus-per-task=8",
            "--mem=64G",
            "--time=04:00:00",
            "--gpus=1",
        ],
        "hpo_gpu": [
            "--partition=GPU_ALTERNATE_BATCH_PARTITION,GPU_BATCH_PARTITION",
            "--account=PROJECT_ACCOUNT",
            "--cpus-per-task=8",
            "--mem=64G",
            "--time=24:00:00",
            "--gpus=1",
        ],
        "promotion_gpu": [
            "--partition=GPU_BATCH_PARTITION",
            "--account=PROJECT_ACCOUNT",
            "--cpus-per-task=8",
            "--mem=64G",
            "--time=24:00:00",
            "--gpus=1",
        ],
        "heldout_eval_gpu": [
            "--partition=GPU_BATCH_PARTITION",
            "--account=PROJECT_ACCOUNT",
            "--cpus-per-task=16",
            "--mem=256G",
            "--time=24:00:00",
            "--gpus=1",
        ],
        "merge_cpu": [
            "--partition=CPU_PARTITION",
            "--account=PROJECT_ACCOUNT",
            "--cpus-per-task=4",
            "--mem=32G",
            "--time=01:00:00",
        ],
    }
    assert {
        role_name: profile.role(role_name).scheduler_resource_argv()
        for role_name in expected_arguments
    } == expected_arguments


def test_public_package_exposes_loader_not_forgeable_profile_constructors() -> None:
    for name in (
        "ClusterProfile",
        "ClusterRole",
        "GPURequest",
        "validate_cluster_profile_payload",
    ):
        assert not hasattr(cluster_package, name)
        assert name not in profile_module.__all__

    with pytest.raises(ClusterProfileError, match="load_cluster_profile"):
        profile_module._ClusterProfile()


@pytest.mark.parametrize("python_executable", ["python3", "//opt/project/bin/python"])
def test_python_executable_requires_one_normalized_absolute_posix_path(
    python_executable: str,
) -> None:
    payload = _example_payload()
    payload["environment"]["python_executable"] = python_executable

    with pytest.raises(ClusterProfileError, match="absolute non-root normalized POSIX"):
        _validated(payload)


def test_profile_path_precedence_is_cli_then_environment_then_ignored_default(
    tmp_path: Path,
) -> None:
    repository_root = tmp_path / "repository"
    repository_root.mkdir()
    explicit = tmp_path / "explicit.json"
    environment_path = tmp_path / "environment.json"

    assert resolve_cluster_profile_path(
        explicit,
        repository_root=repository_root,
        environment={"MI_CLUSTER_PROFILE": str(environment_path)},
    ) == explicit.resolve()
    assert resolve_cluster_profile_path(
        None,
        repository_root=repository_root,
        environment={"MI_CLUSTER_PROFILE": str(environment_path)},
    ) == environment_path.resolve()
    assert resolve_cluster_profile_path(
        None,
        repository_root=repository_root,
        environment={},
    ) == (repository_root / ".cluster.json").resolve()


def test_missing_profile_error_explains_all_supported_sources(tmp_path: Path) -> None:
    with pytest.raises(ClusterProfileError, match="--cluster-profile") as error:
        load_cluster_profile(
            None,
            repository_root=tmp_path,
            environment={},
        )

    assert "MI_CLUSTER_PROFILE" in str(error.value)
    assert ".cluster.json" in str(error.value)


def test_role_renders_optional_site_values_and_structured_gpu_request() -> None:
    payload = _example_payload()
    role_payload = payload["roles"]["hpo_gpu"]
    role_payload.update(
        {
            "qos": "research_qos",
            "account": "project_account",
            "constraint": "gpu_memory_class",
            "reservation": "collaboration_window",
            "gpu_request": {
                "option": "gres",
                "count": 1,
                "gpu_type": "accelerator_type",
            },
            "exclusive": True,
            "temporary_disk": "20G",
        }
    )

    role = _validated(payload).role("hpo_gpu")

    assert role.scheduler_resource_argv() == [
        "--partition=gpu_partition",
        "--qos=research_qos",
        "--account=project_account",
        "--constraint=gpu_memory_class",
        "--reservation=collaboration_window",
        "--cpus-per-task=8",
        "--mem=64G",
        "--time=08:00:00",
        "--gres=gpu:accelerator_type:1",
        "--tmp=20G",
        "--exclusive",
    ]


def test_optional_scheduler_values_may_all_be_absent() -> None:
    payload = _example_payload()
    role_payload = payload["roles"]["hpo_gpu"]
    role_payload.pop("partition")

    role = _validated(payload).role("hpo_gpu")

    assert all(
        not argument.startswith(("--partition=", "--qos=", "--account="))
        for argument in role.scheduler_resource_argv()
    )
    assert "--gpus=1" in role.scheduler_resource_argv()


@pytest.mark.parametrize("omit_field", [False, True])
def test_role_may_use_partition_default_walltime(omit_field: bool) -> None:
    payload = _example_payload()
    role_payload = payload["roles"]["heldout_eval_gpu"]
    if omit_field:
        role_payload.pop("time_limit")
    else:
        role_payload["time_limit"] = None

    role = _validated(payload).role("heldout_eval_gpu")

    assert role.time_limit is None
    assert all(
        not argument.startswith("--time=")
        for argument in role.scheduler_resource_argv()
    )


def test_arbitrary_sbatch_arguments_are_not_part_of_the_profile_contract() -> None:
    payload = _example_payload()
    payload["roles"]["hpo_gpu"]["extra_sbatch_args"] = ["--requeue"]

    with pytest.raises(ClusterProfileError, match="unsupported field"):
        _validated(payload)


@pytest.mark.parametrize("value", ["type:2", "type,other", "type/value", "--type"])
def test_gpu_type_names_are_atomic(value: str) -> None:
    payload = _example_payload()
    payload["roles"]["hpo_gpu"]["gpu_request"]["gpu_type"] = value

    with pytest.raises(ClusterProfileError, match="atomic SLURM resource name"):
        _validated(payload)


def test_gpu_request_rejects_configurable_resource_name() -> None:
    payload = _example_payload()
    payload["roles"]["hpo_gpu"]["gpu_request"]["resource_name"] = None

    with pytest.raises(ClusterProfileError, match="unsupported field"):
        _validated(payload)


@pytest.mark.parametrize(
    ("role_name", "gpu_request"),
    [
        ("hpo_gpu", None),
        ("hpo_gpu", {"option": "gpus", "count": 2}),
        ("merge_cpu", {"option": "gpus", "count": 1}),
    ],
)
def test_gpu_contract_is_cross_checked(
    role_name: str,
    gpu_request: dict | None,
) -> None:
    payload = _example_payload()
    payload["roles"][role_name]["gpu_request"] = gpu_request

    with pytest.raises(ClusterProfileError, match="GPU|gpu"):
        _validated(payload)


def test_boolean_does_not_substitute_for_integer_resource_fields() -> None:
    payload = _example_payload()
    payload["roles"]["hpo_gpu"]["cpus_per_task"] = True

    with pytest.raises(ClusterProfileError, match="positive integer"):
        _validated(payload)


@pytest.mark.parametrize("name", ["HOME", "PATH", "PWD"])
def test_scratch_environment_rejects_process_and_home_variables(name: str) -> None:
    payload = _example_payload()
    payload["storage"]["scratch_environment_variable"] = name

    with pytest.raises(ClusterProfileError, match="not scheduler-provided job scratch"):
        _validated(payload)


def test_profile_rejects_unknown_fields_and_missing_required_roles() -> None:
    payload = _example_payload()
    payload["site_policy"] = "implicit"
    with pytest.raises(ClusterProfileError, match="unsupported field"):
        _validated(payload)

    payload = _example_payload()
    del payload["roles"]["heldout_eval_gpu"]
    with pytest.raises(ClusterProfileError, match="heldout_eval_gpu"):
        _validated(payload)

    payload = _example_payload()
    payload["roles"]["unmaintained_gpu"] = copy.deepcopy(
        payload["roles"]["hpo_gpu"]
    )
    with pytest.raises(ClusterProfileError, match="unsupported: unmaintained_gpu"):
        _validated(payload)


@pytest.mark.parametrize("schema_version", [1.0, True])
def test_schema_version_requires_an_exact_integer(schema_version: object) -> None:
    payload = _example_payload()
    payload["schema_version"] = schema_version

    with pytest.raises(ClusterProfileError, match="schema_version must equal 1"):
        _validated(payload)


def test_duplicate_json_keys_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")

    with pytest.raises(ClusterProfileError, match="duplicate JSON key"):
        load_cluster_profile(path, repository_root=tmp_path)


def test_bootstrap_script_content_is_digest_bound(tmp_path: Path) -> None:
    bootstrap = tmp_path / "bootstrap.sh"
    bootstrap.write_bytes(b"module load runtime\n")
    payload = _example_payload()
    payload["environment"]["bootstrap_script"] = (
        bootstrap.as_posix() if bootstrap.as_posix().startswith("/") else "/bootstrap.sh"
    )
    if payload["environment"]["bootstrap_script"] != bootstrap.as_posix():
        pytest.skip("Bootstrap content verification requires a POSIX test path.")

    profile = _validated(payload, verify_bootstrap=True)
    assert profile.environment.bootstrap_script is not None
    original_digest = profile.environment.bootstrap_script.sha256
    bootstrap.write_bytes(b"module load other-runtime\n")
    updated = _validated(payload, verify_bootstrap=True)
    assert updated.environment.bootstrap_script is not None
    assert updated.environment.bootstrap_script.sha256 != original_digest


def test_role_binding_is_deterministic_and_exact() -> None:
    payload = _example_payload()
    profile = _validated(payload)
    role_payload = payload["roles"]["hpo_gpu"]
    expected_role_sha256 = hashlib.sha256(
        json.dumps(
            role_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
    ).hexdigest()

    expected = {
        "profile_sha256": profile.sha256,
        "role_name": "hpo_gpu",
        "role_sha256": expected_role_sha256,
        "scheduler_resource_argv": [
            "--partition=gpu_partition",
            "--cpus-per-task=8",
            "--mem=64G",
            "--time=08:00:00",
            "--gpus=1",
            "--tmp=10G",
        ],
        "payload": role_payload,
    }
    assert profile.role_binding("hpo_gpu") == expected
    assert profile.role_binding("hpo_gpu") == expected


def test_execution_exports_and_sbatch_argument_are_deterministic() -> None:
    profile = _validated(_example_payload())
    output_root = "/shared/project/runs/campaign"
    launch_state_root = "/shared/project/runs/campaign/launch"

    exports = profile.environment_exports(
        role_name="hpo_gpu",
        output_root=output_root,
        launch_state_root=launch_state_root,
    )

    assert exports["MI_CLUSTER_PROFILE"].replace("\\", "/") == "/profiles/site.json"
    assert exports["MI_CLUSTER_PROFILE_SHA256"] == profile.sha256
    assert exports["MI_CLUSTER_ROLE"] == "hpo_gpu"
    assert exports["MI_CLUSTER_ROLE_SHA256"] == profile.role_binding("hpo_gpu")[
        "role_sha256"
    ]
    assert exports["MI_CLUSTER_PYTHON_EXECUTABLE"] == "/opt/project/bin/python"
    assert exports["MI_CLUSTER_BOOTSTRAP_SCRIPT"] == ""
    assert exports["MI_CLUSTER_BOOTSTRAP_SHA256"] == ""
    assert exports["MI_DATA_ROOT"] == "/shared/project/data"
    assert exports["MI_PERSISTENT_ROOT"] == "/shared/project/runs"
    assert exports["MI_OUTPUT_ROOT"] == output_root
    assert exports["MI_LAUNCH_STATE_ROOT"] == launch_state_root
    assert exports["MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE"] == "TMPDIR"
    assert exports["MI_CLUSTER_SCRATCH_MINIMUM_FREE_GIB"] == "10"
    export_argument = profile.sbatch_export_argument(
        role_name="hpo_gpu",
        output_root=output_root,
        launch_state_root=launch_state_root,
    )
    assert export_argument == "--export=" + ",".join(
        f"{name}={value}" for name, value in exports.items()
    )
    assert not export_argument.startswith("--export=ALL")
    exported_names = [
        assignment.split("=", 1)[0]
        for assignment in export_argument.removeprefix("--export=").split(",")
    ]
    assert len(exported_names) == len(set(exported_names))
    assert set(exported_names) == set(exports)
    assert "TMPDIR" not in exported_names


def test_execution_exports_support_omitted_scratch() -> None:
    payload = _example_payload()
    del payload["storage"]["scratch_environment_variable"]
    del payload["storage"]["scratch_minimum_free_gib"]
    profile = _validated(payload)

    exports = profile.environment_exports(
        role_name="merge_cpu",
        output_root="/shared/project/runs/campaign",
        launch_state_root="/shared/project/runs/campaign/launch",
    )

    assert exports["MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE"] == ""
    assert exports["MI_CLUSTER_SCRATCH_MINIMUM_FREE_GIB"] == ""


def test_execution_exports_reject_unverified_bootstrap_and_unsafe_values() -> None:
    payload = _example_payload()
    payload["environment"]["bootstrap_script"] = "/cluster/bootstrap.sh"
    profile = _validated(payload, verify_bootstrap=False)
    with pytest.raises(ClusterProfileError, match="unverified bootstrap"):
        profile.environment_exports(
            role_name="hpo_gpu",
            output_root="/shared/project/runs/campaign",
            launch_state_root="/shared/project/runs/campaign/launch",
        )

    payload = _example_payload()
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    profile = _validate_cluster_profile_payload(
        payload,
        profile_path=Path("/profiles/site,unsafe.json"),
        profile_sha256=hashlib.sha256(encoded).hexdigest(),
        verify_bootstrap=False,
    )
    with pytest.raises(ClusterProfileError, match="unsafe for sbatch"):
        profile.environment_exports(
            role_name="hpo_gpu",
            output_root="/shared/project/runs/campaign",
            launch_state_root="/shared/project/runs/campaign/launch",
        )


def test_persistent_path_resolution_accepts_root_and_children_only() -> None:
    profile = _validated(_example_payload())

    assert (
        profile.resolve_persistent_path(
            "/shared/project/runs",
            context="run root",
        )
        == "/shared/project/runs"
    )
    assert (
        profile.resolve_persistent_path(
            "/shared/project/runs/campaign/results",
            context="result path",
        )
        == "/shared/project/runs/campaign/results"
    )
    for invalid in (
        "/",
        "//",
        "//shared/project/runs",
        "/shared//project/runs",
        "/shared/project/other",
        "/shared/project/runs/../escape",
        "relative/path",
    ):
        with pytest.raises(ClusterProfileError):
            profile.resolve_persistent_path(invalid, context="run path")


@pytest.mark.parametrize(
    ("duration", "seconds"),
    [
        ("20", 1_200),
        ("20:30", 1_230),
        ("08:20:30", 30_030),
        ("2-08:20:30", 202_830),
        ("1-02", 93_600),
        ("1-02:03", 93_780),
        ("0-01", 3_600),
        ("0-00:30", 1_800),
    ],
)
def test_slurm_duration_parser_accepts_finite_standard_forms(
    duration: str,
    seconds: int,
) -> None:
    assert slurm_duration_seconds(duration) == seconds


@pytest.mark.parametrize("duration", ["0", "infinite", "08:60:00", "08:00:60"])
def test_slurm_duration_parser_rejects_nonfinite_or_invalid_forms(duration: str) -> None:
    with pytest.raises(ClusterProfileError):
        slurm_duration_seconds(duration)


def test_job_environment_checks_home_scratch_and_capacity(monkeypatch) -> None:
    profile = _validated(_example_payload())
    monkeypatch.setattr(Path, "is_dir", lambda _path: True)
    monkeypatch.setattr("mi.cluster.profile.os.access", lambda _path, _mode: True)
    monkeypatch.setattr(
        "mi.cluster.profile.shutil.disk_usage",
        lambda _path: SimpleNamespace(free=20 * 1024**3),
    )

    scratch = profile.validate_job_environment(
        environment={
            "HOME": "/home/researcher",
            "SLURM_JOB_ID": "123",
            "TMPDIR": "/local/job-123",
        },
    )

    assert str(scratch).replace("\\", "/").endswith("/local/job-123")


def test_job_environment_rejects_scratch_resolving_to_filesystem_root(
    monkeypatch,
) -> None:
    profile = _validated(_example_payload())
    monkeypatch.setattr(Path, "resolve", lambda _path: Path("/"))

    with pytest.raises(ClusterProfileError, match="filesystem root"):
        profile.validate_job_environment(
            environment={
                "SLURM_JOB_ID": "123",
                "TMPDIR": "/scheduler/job-scratch",
            },
        )


@pytest.mark.parametrize(
    "scratch",
    [
        "/shared/project/data/scratch/job-123",
        "/shared/project/runs/scratch/job-123",
        "/shared/project",
    ],
)
def test_job_environment_rejects_scratch_overlapping_persistent_storage(
    scratch: str,
) -> None:
    profile = _validated(_example_payload())

    with pytest.raises(ClusterProfileError, match="must not overlap"):
        profile.validate_job_environment(
            environment={
                "SLURM_JOB_ID": "123",
                "TMPDIR": scratch,
            },
        )


def test_job_environment_rejects_scratch_without_slurm_binding() -> None:
    profile = _validated(_example_payload())

    with pytest.raises(ClusterProfileError, match="SLURM_JOB_ID"):
        profile.validate_job_environment(
            environment={"TMPDIR": "/local/job-123"},
        )


def test_job_environment_rejects_scratch_on_persistent_filesystem(
    monkeypatch,
) -> None:
    profile = _validated(_example_payload())
    monkeypatch.setattr(Path, "is_dir", lambda _path: True)
    monkeypatch.setattr(Path, "exists", lambda _path: True)
    monkeypatch.setattr(Path, "stat", lambda _path: SimpleNamespace(st_dev=7))
    monkeypatch.setattr("mi.cluster.profile.os.access", lambda _path, _mode: True)

    with pytest.raises(ClusterProfileError, match="filesystem distinct"):
        profile.validate_job_environment(
            environment={
                "SLURM_JOB_ID": "123",
                "TMPDIR": "/local/job-123",
            },
        )


def test_job_environment_accepts_tmpdir_rebound_below_resolved_scratch(
    monkeypatch,
) -> None:
    profile = _validated(_example_payload())
    monkeypatch.setattr(Path, "is_dir", lambda _path: True)
    monkeypatch.setattr("mi.cluster.profile.os.access", lambda _path, _mode: True)
    monkeypatch.setattr(
        "mi.cluster.profile.shutil.disk_usage",
        lambda _path: SimpleNamespace(free=20 * 1024**3),
    )

    scratch = profile.validate_job_environment(
        environment={
            "SLURM_JOB_ID": "123",
            "MI_SCRATCH_ROOT": "/local/job-123",
            "TMPDIR": "/local/job-123/tmp",
        },
    )

    assert str(scratch).replace("\\", "/").endswith("/local/job-123")


def test_omitted_profile_scratch_rejects_shared_override() -> None:
    payload = _example_payload()
    del payload["storage"]["scratch_environment_variable"]
    del payload["storage"]["scratch_minimum_free_gib"]
    profile = _validated(payload)

    with pytest.raises(ClusterProfileError, match="must not overlap"):
        profile.validate_job_environment(
            environment={
                "SLURM_JOB_ID": "123",
                "MI_SCRATCH_ROOT": "/shared/project/runs/scratch/job-123",
            },
        )


def test_omitted_profile_scratch_rejects_nonisolated_tmp_override() -> None:
    payload = _example_payload()
    del payload["storage"]["scratch_environment_variable"]
    del payload["storage"]["scratch_minimum_free_gib"]
    profile = _validated(payload)

    with pytest.raises(ClusterProfileError, match="isolated job path under /tmp"):
        profile.validate_job_environment(
            environment={
                "SLURM_JOB_ID": "123",
                "MI_SCRATCH_ROOT": "/tmp/shared",
            },
        )


def test_omitted_profile_scratch_accepts_isolated_job_fallback(monkeypatch) -> None:
    payload = _example_payload()
    del payload["storage"]["scratch_environment_variable"]
    del payload["storage"]["scratch_minimum_free_gib"]
    profile = _validated(payload)
    monkeypatch.setattr(Path, "is_dir", lambda _path: True)
    monkeypatch.setattr("mi.cluster.profile.os.access", lambda _path, _mode: True)

    scratch = profile.validate_job_environment(
        environment={
            "SLURM_JOB_ID": "123",
            "MI_SCRATCH_ROOT": "/tmp/mi-user/123-4",
        },
    )

    assert str(scratch).replace("\\", "/").endswith("/tmp/mi-user/123-4")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("data_root", "/home/researcher/data"),
        ("persistent_root", "/home/researcher/runs"),
    ],
)
def test_job_environment_rejects_profile_workload_roots_under_home(
    field: str,
    value: str,
) -> None:
    payload = _example_payload()
    payload["storage"][field] = value
    del payload["storage"]["scratch_environment_variable"]
    del payload["storage"]["scratch_minimum_free_gib"]
    profile = _validated(payload)

    with pytest.raises(ClusterProfileError, match="outside the cluster home"):
        profile.validate_job_environment(environment={"HOME": "/home/researcher"})


@pytest.mark.parametrize("variable", ["MI_OUTPUT_ROOT", "MI_LAUNCH_STATE_ROOT"])
def test_job_environment_rejects_derived_persistent_roots_under_home(
    variable: str,
) -> None:
    payload = _example_payload()
    del payload["storage"]["scratch_environment_variable"]
    del payload["storage"]["scratch_minimum_free_gib"]
    profile = _validated(payload)

    with pytest.raises(ClusterProfileError, match="outside the cluster home"):
        profile.validate_job_environment(
            environment={
                "HOME": "/shared/project/runs/researcher",
                variable: "/shared/project/runs/researcher/campaign",
            }
        )


def test_job_scratch_is_optional() -> None:
    payload = _example_payload()
    del payload["storage"]["scratch_environment_variable"]
    del payload["storage"]["scratch_minimum_free_gib"]
    profile = _validated(payload)

    assert profile.validate_job_environment(environment={}) is None


def test_snapshot_is_detached_from_mutable_input() -> None:
    payload = _example_payload()
    original = copy.deepcopy(payload)
    profile = _validated(payload)
    payload["schema_version"] = 2

    assert profile.snapshot()["payload"] == original
    assert profile.snapshot()["sha256"] == profile.sha256
    assert profile.snapshot()["bootstrap_script"] is None


def test_validated_profile_payload_and_roles_are_deeply_immutable() -> None:
    profile = _validated(_example_payload())

    with pytest.raises(TypeError):
        profile.payload["schema_version"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        profile.payload["roles"]["hpo_gpu"]["memory"] = "1G"  # type: ignore[index]
    with pytest.raises(TypeError):
        profile.roles["hpo_gpu"] = profile.role("canary_gpu")  # type: ignore[index]
