#!/bin/bash

# Site-neutral runtime isolation for profile-bound LoG post-HPO jobs.

configure_log_post_hpo_environment() {
    if [[ $# -ne 1 ]]; then
        echo "configure_log_post_hpo_environment requires one phase label." >&2
        return 2
    fi
    if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURMD_NODENAME:-}" ]]; then
        echo "LoG post-HPO work requires a SLURM compute allocation." >&2
        return 2
    fi
    local required_name required_value
    for required_name in \
        MI_CLUSTER_PYTHON_EXECUTABLE MI_DATA_ROOT MI_OUTPUT_ROOT MI_PROJECT_ROOT; do
        required_value="${!required_name:-}"
        if [[ -z "${required_value}" || "${required_value}" == *$'\n'* || "${required_value}" == *$'\r'* ]]; then
            echo "Missing or unsafe profile export ${required_name}." >&2
            return 2
        fi
    done
    case "${MI_CLUSTER_PYTHON_EXECUTABLE}" in
        /*) ;;
        *) echo "Profile Python executable must be absolute." >&2; return 2 ;;
    esac
    if [[ ! -x "${MI_CLUSTER_PYTHON_EXECUTABLE}" ]]; then
        echo "Profile Python executable is unavailable: ${MI_CLUSTER_PYTHON_EXECUTABLE}." >&2
        return 2
    fi
    if [[ -n "${MI_CLUSTER_BOOTSTRAP_SCRIPT:-}" ]]; then
        if [[ ! -f "${MI_CLUSTER_BOOTSTRAP_SCRIPT}" ]]; then
            echo "Profile bootstrap script is missing: ${MI_CLUSTER_BOOTSTRAP_SCRIPT}." >&2
            return 2
        fi
        local observed_bootstrap_sha
        observed_bootstrap_sha="$(
            "${MI_CLUSTER_PYTHON_EXECUTABLE}" -c \
                'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' \
                "${MI_CLUSTER_BOOTSTRAP_SCRIPT}"
        )"
        if [[ "${observed_bootstrap_sha}" != "${MI_CLUSTER_BOOTSTRAP_SHA256:-}" ]]; then
            echo "Profile bootstrap script changed after planning." >&2
            return 2
        fi
        # shellcheck disable=SC1090
        source "${MI_CLUSTER_BOOTSTRAP_SCRIPT}"
    fi
    if [[ ! -x "${MI_CLUSTER_PYTHON_EXECUTABLE}" ]]; then
        echo "Profile Python executable is unavailable: ${MI_CLUSTER_PYTHON_EXECUTABLE}." >&2
        return 2
    fi
    local scratch_base
    if [[ -n "${MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE:-}" ]]; then
        scratch_base="${!MI_CLUSTER_SCRATCH_ENVIRONMENT_VARIABLE:-}"
    else
        scratch_base="/tmp"
    fi
    case "${scratch_base}" in
        /*) ;;
        *) echo "Profile scratch must be an absolute path." >&2; return 2 ;;
    esac
    if [[ "${scratch_base}" == "/" ]]; then
        echo "Profile scratch must not be the filesystem root." >&2
        return 2
    fi
    local task_suffix="${SLURM_ARRAY_TASK_ID:+-${SLURM_ARRAY_TASK_ID}}"
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONUNBUFFERED=1
    export MI_SCRATCH_ROOT="${scratch_base%/}/log-post-hpo-${SLURM_JOB_ID}-$1${task_suffix}"
    export MI_CACHE_ROOT="${MI_SCRATCH_ROOT}/cache"
    export MI_MODEL_CACHE_ROOT="${MI_DATA_ROOT%/}/official_interpbench_models"
    unset HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_DATASETS_CACHE
    unset TRANSFORMERS_CACHE TORCH_HOME WANDB_DIR WANDB_CACHE_DIR
    unset WANDB_CONFIG_DIR WANDB_DATA_DIR XDG_CACHE_HOME TRITON_CACHE_DIR
    unset JAX_COMPILATION_CACHE_DIR CUDA_CACHE_PATH
    export HF_HOME="${MI_CACHE_ROOT}/huggingface"
    export HF_HUB_CACHE="${HF_HOME}/hub"
    export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
    export HF_DATASETS_CACHE="${HF_HOME}/datasets"
    export TORCH_HOME="${MI_CACHE_ROOT}/torch"
    export WANDB_DIR="${MI_CACHE_ROOT}/wandb"
    export WANDB_CACHE_DIR="${WANDB_DIR}"
    export WANDB_CONFIG_DIR="${WANDB_DIR}/config"
    export WANDB_DATA_DIR="${WANDB_DIR}/data"
    export XDG_CACHE_HOME="${MI_CACHE_ROOT}/xdg"
    export TRITON_CACHE_DIR="${MI_CACHE_ROOT}/triton"
    export JAX_COMPILATION_CACHE_DIR="${MI_CACHE_ROOT}/jax"
    export CUDA_CACHE_PATH="${MI_CACHE_ROOT}/cuda"
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    mkdir -p \
        "${MI_OUTPUT_ROOT}" "${MI_SCRATCH_ROOT}" "${MI_CACHE_ROOT}" \
        "${MI_MODEL_CACHE_ROOT}" \
        "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TORCH_HOME}" \
        "${WANDB_CONFIG_DIR}" "${WANDB_DATA_DIR}" "${XDG_CACHE_HOME}" \
        "${TRITON_CACHE_DIR}" "${JAX_COMPILATION_CACHE_DIR}" "${CUDA_CACHE_PATH}"
    local project_pythonpath="${MI_PROJECT_ROOT}/src:${MI_PROJECT_ROOT}/submodules/acdc:${MI_PROJECT_ROOT}/submodules/auto-circuit:${MI_PROJECT_ROOT}/submodules/iit:${MI_PROJECT_ROOT}/submodules/mib-circuit-track:${MI_PROJECT_ROOT}/submodules/mib-circuit-track/EAP-IG/src:${MI_PROJECT_ROOT}/submodules/interpbench:${MI_PROJECT_ROOT}/submodules/tracr:${MI_PROJECT_ROOT}"
    export PYTHONPATH="${project_pythonpath}"
}
