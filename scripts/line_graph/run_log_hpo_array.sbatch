#!/bin/bash
# Runs one task of the hyperparameter-search array through log_hpo_array_worker.
# Partition, QoS, account, and every resource limit come from the cluster profile on the launcher's sbatch command line.
#SBATCH --no-requeue

set -euo pipefail

if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
    echo "Usage: run_log_hpo_array.sbatch HPO_PROFILE RUN_ROOT SOURCE_CHECKOUT GLOBAL_OFFSET [EVALUATION_MAX_CONTEXT_EDGES_PER_BATCH]" >&2
    exit 2
fi
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "The LoG worker requires a SLURM array allocation." >&2
    exit 2
fi

PROJECT_ROOT="$(pwd -P)"
export PROJECT_ROOT
# shellcheck source=log_hpo_environment.sh
source "${PROJECT_ROOT}/scripts/line_graph/log_hpo_environment.sh"
configure_log_hpo_environment

worker_args=(
    -u
    -m scripts.line_graph.log_hpo_array_worker
    --hpo-profile "$1"
    --run-root "$2"
    --source-checkout-json "$3"
    --global-row-offset "$4"
)
if [ -n "${5:-}" ]; then
    worker_args+=(--evaluation-max-context-edges-per-batch "$5")
fi
exec "${MI_CLUSTER_PYTHON_EXECUTABLE}" "${worker_args[@]}"
