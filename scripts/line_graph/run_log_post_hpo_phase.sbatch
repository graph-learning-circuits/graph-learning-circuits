#!/bin/bash
# Runs one post-HPO phase — promotion, evaluation, or merge — through log_post_hpo_array_worker.
# Partition, QoS, account, and every resource limit come from the cluster profile on the launcher's sbatch command line.
#SBATCH -J log-post-hpo
#SBATCH --no-requeue

set -Eeuo pipefail
export PATH=/usr/bin:/bin

if [[ $# -ne 2 ]]; then
    echo "Usage: sbatch <profile resource flags> scripts/line_graph/run_log_post_hpo_phase.sbatch <plan-json> <promotion|evaluation|merge>" >&2
    exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURMD_NODENAME:-}" ]]; then
    echo "LoG post-HPO work requires a SLURM compute allocation." >&2
    exit 2
fi
if [[ "${SLURM_RESTART_COUNT:-0}" != "0" ]]; then
    echo "Restarted LoG post-HPO jobs require manual recovery review." >&2
    exit 2
fi
phase="$2"
case "${phase}" in
    promotion|evaluation|merge) ;;
    *) echo "Unsupported LoG post-HPO phase: ${phase}." >&2; exit 2 ;;
esac
export MI_PROJECT_ROOT="$(pwd -P)"
source "${MI_PROJECT_ROOT}/scripts/line_graph/log_post_hpo_environment.sh"
configure_log_post_hpo_environment "${phase}"

"${MI_CLUSTER_PYTHON_EXECUTABLE}" -u -m scripts.line_graph.log_post_hpo_array_worker \
    --plan "$1" \
    --phase "${phase}"
