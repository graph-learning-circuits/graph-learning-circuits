#!/bin/bash
# Runs the CPU merge that picks each arm's winner and writes hpo_campaign.json.
# Partition, QoS, account, and every resource limit come from the cluster profile on the launcher's sbatch command line.
#SBATCH --no-requeue

set -euo pipefail

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
    echo "Usage: run_log_hpo_merge.sbatch HPO_PROFILE RUN_ROOT SOURCE_CHECKOUT [CAMPAIGN]" >&2
    exit 2
fi

PROJECT_ROOT="$(pwd -P)"
export PROJECT_ROOT
# shellcheck source=log_hpo_environment.sh
source "${PROJECT_ROOT}/scripts/line_graph/log_hpo_environment.sh"
configure_log_hpo_environment

merge_args=(
    --merge
    --hpo-profile "$1"
    --run-root "$2"
    --source-checkout-json "$3"
)
if [ "$#" -eq 4 ]; then
    merge_args+=(--campaign "$4")
fi

exec "${MI_CLUSTER_PYTHON_EXECUTABLE}" -u \
    -m scripts.line_graph.launch_log_hpo \
    "${merge_args[@]}"
