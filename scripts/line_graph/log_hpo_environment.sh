#!/bin/bash

# Site-neutral runtime isolation for the hyperparameter-search array and merge jobs, which source it.
# It requires the profile exports the launcher passes through sbatch, and derives every cache and scratch path from them.

set -euo pipefail

configure_log_hpo_environment() {
    : "${PROJECT_ROOT:?PROJECT_ROOT is required.}"
    : "${MI_CLUSTER_PYTHON_EXECUTABLE:?Cluster Python is required.}"
    : "${MI_DATA_ROOT:?Data root is required.}"
    : "${MI_OUTPUT_ROOT:?Output root is required.}"
    : "${SLURM_JOB_ID:?A SLURM allocation is required.}"

    if [ -n "${MI_CLUSTER_BOOTSTRAP_SCRIPT:-}" ]; then
        # shellcheck source=/dev/null
        source "${MI_CLUSTER_BOOTSTRAP_SCRIPT}"
    fi

    local scratch_variable="${MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE:-}"
    if [ -n "${scratch_variable}" ]; then
        MI_SCRATCH_ROOT="${!scratch_variable:-}"
    else
        MI_SCRATCH_ROOT="/tmp/mi-log-hpo-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}"
    fi
    if [ -z "${MI_SCRATCH_ROOT}" ]; then
        echo "Configured scratch directory is empty." >&2
        return 1
    fi

    MI_CACHE_ROOT="${MI_DATA_ROOT}/cache"
    export MI_SCRATCH_ROOT MI_CACHE_ROOT
    export DATA_ROOT="${MI_DATA_ROOT}"
    export HF_HOME="${MI_CACHE_ROOT}/huggingface"
    export HF_HUB_CACHE="${HF_HOME}/hub"
    export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
    export HF_DATASETS_CACHE="${HF_HOME}/datasets"
    export TORCH_HOME="${MI_CACHE_ROOT}/torch"
    export WANDB_DIR="${MI_CACHE_ROOT}/wandb"
    export TMPDIR="${MI_SCRATCH_ROOT}/tmp"
    export TMP="${TMPDIR}"
    export TEMP="${TMPDIR}"
    export XDG_CACHE_HOME="${MI_SCRATCH_ROOT}/xdg"
    export TRITON_CACHE_DIR="${MI_SCRATCH_ROOT}/triton"
    export TORCHINDUCTOR_CACHE_DIR="${MI_SCRATCH_ROOT}/torchinductor"
    export CUDA_CACHE_PATH="${MI_SCRATCH_ROOT}/cuda"
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONUNBUFFERED=1
    unset TRANSFORMERS_CACHE
    mkdir -p \
        "${HF_HUB_CACHE}" \
        "${HF_DATASETS_CACHE}" \
        "${TORCH_HOME}" \
        "${WANDB_DIR}" \
        "${TMPDIR}" \
        "${XDG_CACHE_HOME}" \
        "${TRITON_CACHE_DIR}" \
        "${TORCHINDUCTOR_CACHE_DIR}" \
        "${CUDA_CACHE_PATH}" \
        "${MI_OUTPUT_ROOT}"

    export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}/submodules/acdc:${PROJECT_ROOT}/submodules/auto-circuit:${PROJECT_ROOT}/submodules/iit:${PROJECT_ROOT}/submodules/mib-circuit-track:${PROJECT_ROOT}/submodules/mib-circuit-track/EAP-IG/src:${PROJECT_ROOT}/submodules/interpbench:${PROJECT_ROOT}/submodules/tracr:${PROJECT_ROOT}"
}
