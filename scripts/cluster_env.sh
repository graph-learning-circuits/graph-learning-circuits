#!/bin/bash

# Source this inside a cluster shell from the repo root to get the standard
# environment for ad-hoc srun / interactive runs.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

resolve_conda_sh() {
    if [ -n "${CONDA_SH:-}" ] && [ -f "${CONDA_SH}" ]; then
        printf '%s\n' "${CONDA_SH}"
        return 0
    fi
    if [ -n "${CONDA_EXE:-}" ]; then
        local conda_base
        conda_base="$(dirname "$(dirname "${CONDA_EXE}")")"
        if [ -f "${conda_base}/etc/profile.d/conda.sh" ]; then
            printf '%s\n' "${conda_base}/etc/profile.d/conda.sh"
            return 0
        fi
    fi
    if command -v conda >/dev/null 2>&1; then
        local conda_base
        conda_base="$(conda info --base 2>/dev/null)"
        if [ -n "${conda_base}" ] && [ -f "${conda_base}/etc/profile.d/conda.sh" ]; then
            printf '%s\n' "${conda_base}/etc/profile.d/conda.sh"
            return 0
        fi
    fi
    if [ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]; then
        printf '%s\n' "${HOME}/miniforge3/etc/profile.d/conda.sh"
        return 0
    fi
    return 1
}

if [ -z "${MI_DATA_ROOT:-}" ]; then
    if [ -n "${DATA_ROOT:-}" ]; then
        MI_DATA_ROOT="${DATA_ROOT}"
    elif [ -s "${PROJECT_ROOT}/.data_dir" ]; then
        MI_DATA_ROOT="$(cat "${PROJECT_ROOT}/.data_dir")"
    else
        MI_DATA_ROOT="${PROJECT_ROOT}/.local-data/mi"
    fi
fi
MI_OUTPUT_ROOT="${MI_OUTPUT_ROOT:-${MI_DATA_ROOT}/output}"
MI_PERSISTENT_ROOT="${MI_PERSISTENT_ROOT:-${MI_DATA_ROOT}}"
MI_CACHE_ROOT="${MI_CACHE_ROOT:-${MI_DATA_ROOT}/cache}"

_mi_requested_scratch="${MI_SCRATCH_ROOT:-}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    case "${SLURM_JOB_ID}" in
        *[!0-9]*)
            echo "cluster_env: SLURM_JOB_ID must be numeric." >&2
            return 1 2>/dev/null || exit 1
            ;;
    esac
    if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
        case "${SLURM_ARRAY_TASK_ID}" in
            *[!0-9]*)
                echo "cluster_env: SLURM_ARRAY_TASK_ID must be numeric." >&2
                return 1 2>/dev/null || exit 1
                ;;
        esac
    fi
    _mi_scratch_variable="${MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE:-}"
    if [ -n "${_mi_scratch_variable}" ]; then
        if [[ ! "${_mi_scratch_variable}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
            echo "cluster_env: invalid scheduler scratch variable name '${_mi_scratch_variable}'." >&2
            return 1 2>/dev/null || exit 1
        fi
        MI_SCRATCH_ROOT="${!_mi_scratch_variable:-}"
        if [ -z "${MI_SCRATCH_ROOT}" ]; then
            echo "cluster_env: scheduler scratch variable ${_mi_scratch_variable} is unset or empty." >&2
            return 1 2>/dev/null || exit 1
        fi
    else
        _mi_task_suffix="${SLURM_ARRAY_TASK_ID:+-${SLURM_ARRAY_TASK_ID}}"
        MI_SCRATCH_ROOT="/tmp/mi-job-${SLURM_JOB_ID}${_mi_task_suffix}"
        unset _mi_task_suffix
        if [ -L "${MI_SCRATCH_ROOT}" ]; then
            echo "cluster_env: fallback job scratch must not be a symbolic link: ${MI_SCRATCH_ROOT}" >&2
            return 1 2>/dev/null || exit 1
        fi
        if [ ! -e "${MI_SCRATCH_ROOT}" ]; then
            (umask 077 && mkdir -- "${MI_SCRATCH_ROOT}") 2>/dev/null || true
        fi
        if [ -L "${MI_SCRATCH_ROOT}" ] || [ ! -d "${MI_SCRATCH_ROOT}" ]; then
            echo "cluster_env: failed to create a private fallback job-scratch directory: ${MI_SCRATCH_ROOT}" >&2
            return 1 2>/dev/null || exit 1
        fi
        _mi_current_uid="$(id -u)" || {
            echo "cluster_env: failed to identify the current user." >&2
            return 1 2>/dev/null || exit 1
        }
        _mi_scratch_uid="$(stat -c %u -- "${MI_SCRATCH_ROOT}" 2>/dev/null)" || {
            echo "cluster_env: failed to identify the fallback job-scratch owner." >&2
            return 1 2>/dev/null || exit 1
        }
        _mi_scratch_mode="$(stat -c %a -- "${MI_SCRATCH_ROOT}" 2>/dev/null)" || {
            echo "cluster_env: failed to identify the fallback job-scratch permissions." >&2
            return 1 2>/dev/null || exit 1
        }
        _mi_scratch_resolved="$(readlink -f -- "${MI_SCRATCH_ROOT}" 2>/dev/null)" || {
            echo "cluster_env: failed to resolve the fallback job-scratch directory." >&2
            return 1 2>/dev/null || exit 1
        }
        if [ "${_mi_scratch_uid}" != "${_mi_current_uid}" ] || [ "${_mi_scratch_mode}" != "700" ]; then
            echo "cluster_env: fallback job scratch must be owned by the current user with mode 700." >&2
            return 1 2>/dev/null || exit 1
        fi
        if [ "${_mi_scratch_resolved}" != "${MI_SCRATCH_ROOT}" ]; then
            echo "cluster_env: fallback job scratch must resolve directly beneath /tmp." >&2
            return 1 2>/dev/null || exit 1
        fi
        unset _mi_current_uid _mi_scratch_uid _mi_scratch_mode _mi_scratch_resolved
    fi
    if [ -n "${_mi_requested_scratch}" ] && [ "${_mi_requested_scratch%/}" != "${MI_SCRATCH_ROOT%/}" ]; then
        echo "cluster_env: MI_SCRATCH_ROOT cannot override authenticated job scratch." >&2
        return 1 2>/dev/null || exit 1
    fi
else
    MI_SCRATCH_ROOT="${MI_SCRATCH_ROOT:-${MI_DATA_ROOT}/scratch}"
fi
unset _mi_requested_scratch _mi_scratch_variable

for _mi_root_name in MI_DATA_ROOT MI_OUTPUT_ROOT MI_PERSISTENT_ROOT MI_SCRATCH_ROOT MI_CACHE_ROOT; do
    _mi_root_value="${!_mi_root_name}"
    case "${_mi_root_value}" in
        /*) ;;
        *)
            echo "cluster_env: ${_mi_root_name} must be an absolute path, got '${_mi_root_value}'." >&2
            return 1 2>/dev/null || exit 1
            ;;
    esac
    if [ "${_mi_root_value}" = "/" ]; then
        echo "cluster_env: refusing filesystem root for ${_mi_root_name}." >&2
        return 1 2>/dev/null || exit 1
    fi
done
unset _mi_root_name _mi_root_value

if [ -n "${SLURM_JOB_ID:-}" ]; then
    for _mi_persistent_root in \
        "${MI_DATA_ROOT}" \
        "${MI_OUTPUT_ROOT}" \
        "${MI_PERSISTENT_ROOT}" \
        "${MI_CACHE_ROOT}" \
        "${HOME:-}"; do
        if [ -z "${_mi_persistent_root}" ]; then
            continue
        fi
        case "${MI_SCRATCH_ROOT%/}/" in
            "${_mi_persistent_root%/}/"*)
                echo "cluster_env: job scratch must not overlap persistent storage '${_mi_persistent_root}'." >&2
                return 1 2>/dev/null || exit 1
                ;;
        esac
        case "${_mi_persistent_root%/}/" in
            "${MI_SCRATCH_ROOT%/}/"*)
                echo "cluster_env: job scratch must not contain persistent storage '${_mi_persistent_root}'." >&2
                return 1 2>/dev/null || exit 1
                ;;
        esac
    done
    unset _mi_persistent_root
fi

export MI_DATA_ROOT MI_OUTPUT_ROOT MI_PERSISTENT_ROOT MI_SCRATCH_ROOT MI_CACHE_ROOT
export DATA_ROOT="${MI_DATA_ROOT}"
if [ -n "${MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE:-}" ]; then
    if [ ! -d "${MI_SCRATCH_ROOT}" ] || [ ! -w "${MI_SCRATCH_ROOT}" ]; then
        echo "cluster_env: scheduler-provided job scratch is not a writable directory: ${MI_SCRATCH_ROOT}" >&2
        return 1 2>/dev/null || exit 1
    fi
else
    mkdir -p "${MI_SCRATCH_ROOT}" || {
        echo "cluster_env: failed to create isolated job scratch: ${MI_SCRATCH_ROOT}" >&2
        return 1 2>/dev/null || exit 1
    }
fi
mkdir -p "${MI_DATA_ROOT}" "${MI_OUTPUT_ROOT}" "${MI_CACHE_ROOT}" || {
    echo "cluster_env: failed to create persistent runtime roots." >&2
    return 1 2>/dev/null || exit 1
}

if [ -n "${SLURM_JOB_ID:-}" ]; then
    _mi_scratch_device="$(stat -c %d -- "${MI_SCRATCH_ROOT}" 2>/dev/null)" || {
        echo "cluster_env: failed to identify the job-scratch filesystem." >&2
        return 1 2>/dev/null || exit 1
    }
    for _mi_persistent_root in "${MI_DATA_ROOT}" "${MI_PERSISTENT_ROOT}"; do
        if [ ! -e "${_mi_persistent_root}" ]; then
            continue
        fi
        _mi_persistent_device="$(stat -c %d -- "${_mi_persistent_root}" 2>/dev/null)" || {
            echo "cluster_env: failed to identify a persistent-storage filesystem." >&2
            return 1 2>/dev/null || exit 1
        }
        if [ "${_mi_scratch_device}" = "${_mi_persistent_device}" ]; then
            echo "cluster_env: job scratch must use a filesystem distinct from persistent storage '${_mi_persistent_root}'." >&2
            return 1 2>/dev/null || exit 1
        fi
    done
    unset _mi_scratch_device _mi_persistent_device _mi_persistent_root
fi

# Package-manager caches stay in home so environments remain reusable.
# Reusable model, dataset, and telemetry caches stay with persistent workload
# data. Only attempt-local process and compiler caches use job scratch.
export HF_HOME="${MI_CACHE_ROOT}/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TORCH_HOME="${MI_CACHE_ROOT}/torch"
export WANDB_DIR="${MI_CACHE_ROOT}/wandb"
export WANDB_CACHE_DIR="${MI_CACHE_ROOT}/wandb"
export WANDB_CONFIG_DIR="${MI_CACHE_ROOT}/wandb/config"
export WANDB_DATA_DIR="${MI_CACHE_ROOT}/wandb/data"
export TMPDIR="${MI_SCRATCH_ROOT}/tmp"
export TMP="${TMPDIR}"
export TEMP="${TMPDIR}"
export XDG_CACHE_HOME="${MI_SCRATCH_ROOT}/xdg"
export TRITON_CACHE_DIR="${MI_SCRATCH_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${MI_SCRATCH_ROOT}/torchinductor"
export JAX_COMPILATION_CACHE_DIR="${MI_SCRATCH_ROOT}/jax"
export CUDA_CACHE_PATH="${MI_SCRATCH_ROOT}/cuda"
mkdir -p \
    "${HF_HOME}" \
    "${HF_HUB_CACHE}" \
    "${HF_DATASETS_CACHE}" \
    "${TORCH_HOME}" \
    "${WANDB_DIR}" \
    "${WANDB_CONFIG_DIR}" \
    "${WANDB_DATA_DIR}" \
    "${TMPDIR}" \
    "${XDG_CACHE_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    "${JAX_COMPILATION_CACHE_DIR}" \
    "${CUDA_CACHE_PATH}" || {
        echo "cluster_env: failed to create runtime cache directories." >&2
        return 1 2>/dev/null || exit 1
    }

conda_sh="$(resolve_conda_sh)" || {
    echo "Failed to locate conda.sh. Set CONDA_SH or ensure conda is on PATH." >&2
    return 1 2>/dev/null || exit 1
}
source "${conda_sh}" || {
    echo "Failed to source conda.sh: ${conda_sh}" >&2
    return 1 2>/dev/null || exit 1
}
conda activate "${MI_CONDA_ENV:-mi}" || {
    echo "Failed to activate Conda environment: ${MI_CONDA_ENV:-mi}" >&2
    return 1 2>/dev/null || exit 1
}

# Prefer conda's C++ runtime to match the environment build.
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1

# Line-graph runtime feature materialization can import JAX/Tracr helpers in the
# same process that uses PyTorch on CUDA. Do not let XLA reserve almost all GPU
# memory before the PyTorch graph learner starts.
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}/submodules/acdc:${PROJECT_ROOT}/submodules/auto-circuit:${PROJECT_ROOT}/submodules/iit:${PROJECT_ROOT}/submodules/mib-circuit-track:${PROJECT_ROOT}/submodules/mib-circuit-track/EAP-IG/src:${PROJECT_ROOT}/submodules/interpbench:${PROJECT_ROOT}/submodules/tracr:${PROJECT_ROOT}:${PYTHONPATH:-}"

# Keep the deprecated cache variable out of ad-hoc shells as well as batch
# wrappers so unrelated warnings remain visible.
unset TRANSFORMERS_CACHE
