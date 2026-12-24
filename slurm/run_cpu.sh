#!/usr/bin/env bash
# Slurm cluster launcher (container-based: pyxis/enroot). On a GPU server without a scheduler use
# toaster/run_toaster.sh. One packaged job: submit helper AND sbatch body in one file.
#
# Submit (on the login node, from anywhere; source your copy of configs/environment.example.sh first):
#   bash /path/to/code/slurm/run_cpu.sh audit/heldout_run.py --stage H00 --dry-run-adev
#   PAMWSL_TIME=01:00:00 PAMWSL_CPUS=8 PAMWSL_MEM=32G PAMWSL_JOB_NAME=h00 \
#     bash /path/to/code/slurm/run_cpu.sh audit/heldout_run.py --stage H00 --dry-run-adev
#
# Required environment: PAMWSL_RUNS_ROOT (logs go to $PAMWSL_RUNS_ROOT/logs), PAMWSL_ENVS_ROOT (slurm/inside.sh).
# Overrides (environment, read at submission):
#   PAMWSL_PARTITION  (default: the cluster's default partition). A comma list lets Slurm start the job in
#                     whichever listed partition has room first.
#   PAMWSL_GRES (default none; e.g. gpu:1)
#   PAMWSL_CPUS (32)  PAMWSL_MEM (128G)  PAMWSL_TIME (24:00:00)  PAMWSL_JOB_NAME (pamwsl)
#   PAMWSL_MAX_REQUEUE (5)  PAMWSL_EXCLUDE (default none: comma list of nodes to avoid)
#   PAMWSL_ARRAY (e.g. 0-3: job array; the driver reads SLURM_ARRAY_TASK_ID)
#   PAMWSL_DEPENDENCY (e.g. afterok:<job id>)   PAMWSL_GPU=1 (with PAMWSL_GRES / a GPU partition and
#                     PAMWSL_ENV_NAME=pamwsl_gpu PAMWSL_REQUIREMENTS=<code>/requirements/pamwsl_gpu.txt:
#                     the container keeps the GPU visible, see slurm/inside.sh)
#   PAMWSL_IMAGE (nvcr.io#nvidia/pytorch:25.06-py3, or the path of a local .sqsh copy of that image)
#   PAMWSL_MOUNTS     container mounts (default: the code, data, envs and runs roots read-write, and
#                     PAMWSL_DATASETS_ROOT read-only when it is set)
# Inside the job the python driver exits 75 on USR1/TERM (--signal=B:USR1@300); this script then requeues the job.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  # ---------------------------------------------------------------- submit mode
  CODE=${PAMWSL_CODE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
  RUNS=${PAMWSL_RUNS_ROOT:?set PAMWSL_RUNS_ROOT (see configs/environment.example.sh)}
  LOGS="$RUNS/logs"
  mkdir -p "$LOGS"
  [[ $# -ge 1 ]] || { echo "usage: $0 <script.py relative to the code root> [args...]" >&2; exit 2; }
  [[ -f "$CODE/$1" ]] || { echo "not found: $CODE/$1" >&2; exit 2; }
  TAG=%j; [[ -n "${PAMWSL_ARRAY:-}" ]] && TAG=%A_%a
  args=(--parsable
        --job-name="${PAMWSL_JOB_NAME:-pamwsl}"
        --cpus-per-task="${PAMWSL_CPUS:-32}"
        --mem="${PAMWSL_MEM:-128G}"
        --time="${PAMWSL_TIME:-24:00:00}"
        --signal=B:USR1@300
        --requeue
        --open-mode=append
        --output="$LOGS/%x-$TAG.out"
        --error="$LOGS/%x-$TAG.err"
        --export="ALL,PAMWSL_CODE_ROOT=$CODE")
  [[ -n "${PAMWSL_PARTITION:-}" ]] && args+=(--partition="$PAMWSL_PARTITION")
  [[ -n "${PAMWSL_GRES:-}" ]] && args+=(--gres="$PAMWSL_GRES")
  [[ -n "${PAMWSL_DEPENDENCY:-}" ]] && args+=(--dependency="$PAMWSL_DEPENDENCY")
  [[ -n "${PAMWSL_ARRAY:-}" ]] && args+=(--array="$PAMWSL_ARRAY")
  [[ -n "${PAMWSL_EXCLUDE:-}" ]] && args+=(--exclude="$PAMWSL_EXCLUDE")
  jid=$(sbatch "${args[@]}" "$CODE/slurm/run_cpu.sh" "$@")
  echo "submitted job $jid  (logs: $LOGS/${PAMWSL_JOB_NAME:-pamwsl}-$jid.out)"
  exit 0
fi

# ------------------------------------------------------------------ batch mode
# sbatch runs a spool copy of this file, so the code root comes from the environment.
CODE=${PAMWSL_CODE_ROOT:?PAMWSL_CODE_ROOT must be exported at submission}
IMAGE=${PAMWSL_IMAGE:-nvcr.io#nvidia/pytorch:25.06-py3}
if [[ -z "${PAMWSL_MOUNTS:-}" ]]; then
  m=()
  for d in "$CODE" "${PAMWSL_DATA_ROOT:-}" "${PAMWSL_ENVS_ROOT:-}" "${PAMWSL_RUNS_ROOT:-}"; do
    if [[ -n "$d" ]]; then m+=("$d:$d:rw"); fi
  done
  [[ -n "${PAMWSL_DATASETS_ROOT:-}" ]] && m+=("$PAMWSL_DATASETS_ROOT:$PAMWSL_DATASETS_ROOT:ro")
  PAMWSL_MOUNTS=$(IFS=,; echo "${m[*]}")
fi
MOUNTS=$PAMWSL_MOUNTS
echo "pamwsl job=$SLURM_JOB_ID node=$(hostname) restart=${SLURM_RESTART_COUNT:-0} cpus=${SLURM_CPUS_PER_TASK:-?} args=$*"

child=''
trapped=0
trap 'trapped=1; [[ -z "$child" ]] || kill -USR1 "$child" 2>/dev/null || true' USR1
trap 'trapped=1; [[ -z "$child" ]] || kill -TERM "$child" 2>/dev/null || true' TERM

set +e
srun --container-image="$IMAGE" --container-mounts="$MOUNTS" --container-workdir="$CODE" \
  bash "$CODE/slurm/inside.sh" "$@" &
child=$!
wait "$child"; rc=$?
# A trapped signal makes `wait` return 128+signal while srun may still be shutting down. Wait
# again until one wait completes with no trap in between: that is srun's own exit status (bash
# keeps the status of a reaped background child, so this also holds if srun already exited).
while [[ $trapped -eq 1 ]]; do
  trapped=0
  wait "$child"; r=$?
  [[ $r -eq 127 ]] && break   # status already collected by the preceding (completed) wait
  rc=$r
done
set -e

echo "pamwsl job=$SLURM_JOB_ID finished rc=$rc"
if [[ $rc -eq 75 ]]; then
  if [[ ${SLURM_RESTART_COUNT:-0} -lt ${PAMWSL_MAX_REQUEUE:-5} ]]; then
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
  fi
  echo "requeue limit reached (${PAMWSL_MAX_REQUEUE:-5})" >&2
  exit 75
fi
exit "$rc"
