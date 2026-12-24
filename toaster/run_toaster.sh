#!/usr/bin/env bash
# One job on a GPU server without a scheduler: the GPU-server twin of slurm/run_cpu.sh + slurm/inside.sh.
# The job runs in its own detached tmux session, so it keeps running after ssh disconnects.
#
# Launch (from any shell on the GPU server; source your copy of configs/environment.example.sh first):
#   PAMWSL_RUNS_ROOT=/path/to/runs/<tag> PAMWSL_JOB_NAME=<name> \
#     bash /path/to/code/toaster/run_toaster.sh <script.py relative to the code root> [args...]
#   GPU job:  PAMWSL_GPU=1 [PAMWSL_GPUS=1 | PAMWSL_NGPUS=1] PAMWSL_ENV_NAME=pamwsl_gpu \
#             PAMWSL_REQUIREMENTS=<code>/requirements/pamwsl_gpu.txt ... run_toaster.sh <script> <args>
#
# Environment (read at launch):
#   PAMWSL_RUNS_ROOT   required (logs go to <runs>/logs)
#   PAMWSL_ENVS_ROOT   required (folder of the Python environments, built by toaster/env_build_toaster.sh)
#   PAMWSL_JOB_NAME    (pamwsl)          PAMWSL_CPUS (8): exported as SLURM_CPUS_PER_TASK for the drivers
#   PAMWSL_ENV_NAME    (pamwsl_cpu)      PAMWSL_REQUIREMENTS (<code>/requirements/<env name>.txt)
#   PAMWSL_GPU=1       GPU job; PAMWSL_GPUS=<i[,j]> picks GPUs explicitly, otherwise PAMWSL_NGPUS (1) GPUs are
#                      chosen, completely free ones first. At most PAMWSL_MAX_GPUS (2) GPUs for all live jobs of
#                      this launcher together; PAMWSL_GPU_ALLOW_MORE=1 lifts the cap.
#   PAMWSL_SHARE_GPU   default 1: a GPU another user is using may be taken when it has at least
#                      PAMWSL_SHARE_GPU_MIN_FREE_MIB (61440) MiB free and at most PAMWSL_SHARE_GPU_MAX_USED_MIB (10240)
#                      MiB in use, and no live job of this launcher holds it. Every GPU job then runs with TF
#                      allow-growth and JAX no-preallocation + memory fraction (PAMWSL_JAX_MEM_FRACTION, 0.40), so it
#                      never grabs a whole card; a job on a card with other users gets PAMWSL_GPU_SHARED=1 (drivers
#                      record it). A job that fails (OOM or anything else) is never retried automatically.
#                      PAMWSL_SHARE_GPU=0: completely free GPUs only (no process, < PAMWSL_GPU_MAX_USED_MIB (1024)
#                      MiB in use).
#   PAMWSL_COLOCATE_GPU=<i>  second job on GPU i, which a live job of this launcher already holds; needs
#                      >= PAMWSL_COLOCATE_MIN_FREE_MIB (30720) MiB free; does not count as another GPU
#                      (PAMWSL_COLOCATE_ANY=1: also a GPU no live job holds yet).
#   PAMWSL_ARRAY_TASK  sets SLURM_ARRAY_TASK_ID for drivers that pick their work item from it
#   PAMWSL_PROFILE     (toaster = the GPU-server profile of configs/paths.yaml)
#   PAMWSL_TOASTER_REGISTRY  job registry folder (default ~/.pamwsl_gpu_jobs)
#
# Files: <runs>/logs/<name>-<id>.out / .err (the same provenance lines as on the Slurm cluster:
#   "pamwsl job=<id> node=<host> ...", env READY sha256, code path and code hash),
#   <runs>/logs/<name>-<id>.launch.sh (exact command), <runs>/logs/<name>-<id>.rc (exit code),
#   <runs>/logs/toaster_launch.log (one line per launch); registry <registry>/<id>.env
#   (read by toaster/status_toaster.sh).
# Slurm-shaped variables (SLURM_JOB_ID=<id>, SLURM_CPUS_PER_TASK, SLURM_JOB_NAME, SLURM_JOB_NODELIST=<host>,
# SLURM_RESTART_COUNT=0) are exported so the drivers' provenance and thread-count code run unchanged; there is
# no Slurm and no requeue here (a driver exit 75 is only reported). PAMWSL_HOST_KIND=gpu_server is exported.
# Stop a job: `tmux kill-session -t <session>` (the job shell gets HUP and sends TERM to python).
set -euo pipefail
SELF="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$(basename -- "${BASH_SOURCE[0]}")"
CODE=${PAMWSL_CODE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
REG=${PAMWSL_TOASTER_REGISTRY:-$HOME/.pamwsl_gpu_jobs}
SHARE=${PAMWSL_SHARE_GPU:-1}

if [[ -z "${PAMWSL_TOASTER_INNER:-}" ]]; then
  # ------------------------------------------------------------------------------ launch mode
  [[ $# -ge 1 ]] || { echo "usage: $0 <script.py relative to the code root> [args...]" >&2; exit 2; }
  [[ -f "$CODE/$1" ]] || { echo "not found: $CODE/$1" >&2; exit 2; }
  RUNS=${PAMWSL_RUNS_ROOT:?set PAMWSL_RUNS_ROOT explicitly}
  : "${PAMWSL_ENVS_ROOT:?set PAMWSL_ENVS_ROOT (folder of the Python environments)}"
  NAME=${PAMWSL_JOB_NAME:-pamwsl}
  [[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "PAMWSL_JOB_NAME may only contain [A-Za-z0-9_-]" >&2; exit 2; }
  ENV_NAME=${PAMWSL_ENV_NAME:-pamwsl_cpu}
  case "${PAMWSL_PERCH_FP32:-}" in ""|0|1) ;; *) echo "PAMWSL_PERCH_FP32 must be 0 or 1" >&2; exit 2 ;; esac
  REQ=${PAMWSL_REQUIREMENTS:-$CODE/requirements/$ENV_NAME.txt}
  [[ -f "$REQ" ]] || { echo "requirements not found: $REQ" >&2; exit 2; }
  command -v tmux >/dev/null || { echo "tmux not found" >&2; exit 2; }
  mkdir -p "$RUNS/logs" "$REG"
  ID="t$(date +%y%m%d%H%M%S)$(printf '%03d' $(( $$ % 1000 )))"
  SESSION="${NAME}-${ID}"

  live_gpus() {  # GPUs held by our live jobs (tmux session still present)
    local f s g
    for f in "$REG"/*.env; do
      [[ -e "$f" ]] || continue
      s=$(sed -n 's/^session=//p' "$f"); g=$(sed -n 's/^gpus=//p' "$f")
      if [[ -n "$g" ]] && tmux has-session -t "=$s" 2>/dev/null; then echo "${g//,/ }"; fi
    done | tr ' ' '\n' | sed '/^$/d' | sort -u
    return 0
  }
  gpu_free() {  # $1 = GPU index, $2 = strict|share
    local idx=$1 mode=${2:-strict} uuid used procs apps
    # every query has a timeout and must succeed; a failed or empty answer never counts as "free"
    uuid=$(timeout 20 nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$idx" '$1==i{print $2}') || return 1
    [[ -n "$uuid" ]] || return 1
    used=$(timeout 20 nvidia-smi -i "$idx" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ') || return 1
    [[ "$used" =~ ^[0-9]+$ ]] || return 1
    apps=$(timeout 20 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
    procs=$(printf '%s\n' "$apps" | grep -c "$uuid" || true)
    if [[ "$mode" == share ]]; then
      local total free
      total=$(timeout 20 nvidia-smi -i "$idx" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ') || return 1
      [[ "$total" =~ ^[0-9]+$ ]] || return 1
      free=$(( total - used ))
      (( used <= ${PAMWSL_SHARE_GPU_MAX_USED_MIB:-10240} && free >= ${PAMWSL_SHARE_GPU_MIN_FREE_MIB:-61440} )) || return 1
    else
      (( procs == 0 && used < ${PAMWSL_GPU_MAX_USED_MIB:-1024} )) || return 1
    fi
    ! live_gpus | grep -qx "$idx"
  }

  # One launch at a time: GPU choice, the GPU cap and the registry/tmux step below must not interleave
  # between two parallel launches. The lock is released when this launcher exits.
  mkdir -p "$REG"
  exec 9>"$REG/.launch.lock"
  timeout 300 flock 9 || { echo "another launch has held $REG/.launch.lock for 5 min; giving up" >&2; exit 2; }
  GPUS=""
  if [[ "${PAMWSL_GPU:-0}" == 1 ]]; then
    mine=$(live_gpus | wc -l)
    if [[ -n "${PAMWSL_COLOCATE_GPU:-}" ]]; then
      # A second job on a GPU that a live job of this launcher already holds, only with
      # at least PAMWSL_COLOCATE_MIN_FREE_MIB (30720) MiB free; the GPU count of the cap does not change.
      g=$PAMWSL_COLOCATE_GPU
      # PAMWSL_COLOCATE_ANY=1: any card, also one no live job holds yet
      if [[ "${PAMWSL_COLOCATE_ANY:-0}" != 1 ]]; then
        live_gpus | grep -qx "$g" || { echo "colocate: GPU $g is not held by a live job of ours" >&2; exit 2; }
      fi
      used=$(timeout 20 nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ') || exit 2
      total=$(timeout 20 nvidia-smi -i "$g" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ') || exit 2
      [[ "$used" =~ ^[0-9]+$ && "$total" =~ ^[0-9]+$ ]] || exit 2
      (( total - used >= ${PAMWSL_COLOCATE_MIN_FREE_MIB:-30720} )) || { echo "colocate: GPU $g has only $(( total - used )) MiB free" >&2; exit 2; }
      GPUS=$g
    elif [[ -n "${PAMWSL_GPUS:-}" ]]; then
      for g in ${PAMWSL_GPUS//,/ }; do
        gpu_free "$g" strict || { [[ "$SHARE" != 0 ]] && gpu_free "$g" share; } || { echo "GPU $g is not usable (in use by others beyond the limits, or a live job of ours holds it)" >&2; nvidia-smi; exit 2; }
      done
      GPUS=$PAMWSL_GPUS
    else
      want=${PAMWSL_NGPUS:-1}
      passes=strict; [[ "$SHARE" != 0 ]] && passes="strict share"
      for pass in $passes; do                 # completely free GPUs first, then lightly used ones
        for g in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
          (( $(echo "$GPUS" | tr ',' '\n' | sed '/^$/d' | wc -l) >= want )) && break
          echo ",$GPUS," | grep -q ",$g," && continue
          gpu_free "$g" "$pass" && GPUS=${GPUS:+$GPUS,}$g
        done
      done
      (( $(echo "$GPUS" | tr ',' '\n' | sed '/^$/d' | wc -l) == want )) || { echo "only '$GPUS' free, wanted $want GPU(s)" >&2; nvidia-smi; exit 2; }
    fi
    n=$(echo "$GPUS" | tr ',' '\n' | sed '/^$/d' | wc -l)
    [[ -n "${PAMWSL_COLOCATE_GPU:-}" ]] && live_gpus | grep -qx "$PAMWSL_COLOCATE_GPU" && n=0   # already counted in `mine`
    if (( mine + n > ${PAMWSL_MAX_GPUS:-2} )) && [[ -z "${PAMWSL_GPU_ALLOW_MORE:-}" ]]; then
      echo "GPU cap: live jobs of this launcher already hold $mine GPU(s); $n more would exceed ${PAMWSL_MAX_GPUS:-2} (PAMWSL_GPU_ALLOW_MORE=1 lifts the cap)." >&2; exit 2
    fi
  fi

  LAUNCH="$RUNS/logs/$SESSION.launch.sh"
  {
    echo "#!/usr/bin/env bash"
    echo "# written by toaster/run_toaster.sh at $(date -u +%FT%TZ)"
    while IFS='=' read -r k _; do
      printf 'export %s=%q\n' "$k" "${!k}"
    done < <(env | grep -E '^PAMWSL_[A-Z0-9_]*=' | grep -v '^PAMWSL_TOASTER_INNER=' | sort)
    printf 'export PAMWSL_CODE_ROOT=%q PAMWSL_RUNS_ROOT=%q PAMWSL_JOB_NAME=%q PAMWSL_ENV_NAME=%q PAMWSL_REQUIREMENTS=%q\n' \
      "$CODE" "$RUNS" "$NAME" "$ENV_NAME" "$REQ"
    printf 'export PAMWSL_JOB_ID=%q PAMWSL_TOASTER_SESSION=%q PAMWSL_TOASTER_GPUS=%q PAMWSL_TOASTER_INNER=1\n' "$ID" "$SESSION" "$GPUS"
    if [[ -n "$GPUS" ]]; then
      shared=0; snap=""
      for g in ${GPUS//,/ }; do
        u=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
        snap="$snap$g:${u}MiB_used "; (( u >= ${PAMWSL_GPU_MAX_USED_MIB:-1024} )) && shared=1
      done
      printf 'export PAMWSL_SHARE_GPU=%q PAMWSL_GPU_SHARED=%q PAMWSL_GPU_SHARED_AT_LAUNCH=%q\n' "$SHARE" "$shared" "$snap"
    fi
    printf 'exec bash %q' "$SELF"; printf ' %q' "$@"; echo
  } > "$LAUNCH"
  {
    echo "id=$ID"; echo "session=$SESSION"; echo "name=$NAME"; echo "gpus=$GPUS"; echo "code=$CODE"
    echo "runs=$RUNS"; echo "env=$ENV_NAME"; echo "out=$RUNS/logs/$SESSION.out"; echo "err=$RUNS/logs/$SESSION.err"
    echo "rc_file=$RUNS/logs/$SESSION.rc"; echo "started=$(date -u +%FT%TZ)"; echo "args=$*"
    echo "share_mode=$SHARE"
  } > "$REG/$ID.env"
  # 9>&- : the tmux server (and the job) must not inherit the launch lock, or it would be held for the job's lifetime
  tmux new-session -d -s "$SESSION" "bash $(printf '%q' "$LAUNCH")" 9>&-
  echo "$(date -u +%FT%TZ) launched id=$ID session=$SESSION gpus=${GPUS:-none} env=$ENV_NAME code=$CODE args=$*" >> "$RUNS/logs/toaster_launch.log"
  echo "launched job $ID in tmux session $SESSION (gpus: ${GPUS:-none})"
  echo "logs: $RUNS/logs/$SESSION.out  .err   status: bash $CODE/toaster/status_toaster.sh"
  exit 0
fi

# ------------------------------------------------------------------------------ job mode (inside tmux)
ID=${PAMWSL_JOB_ID:?}
NAME=${PAMWSL_JOB_NAME:-pamwsl}
SESSION=${PAMWSL_TOASTER_SESSION:-$NAME-$ID}
RUNS=${PAMWSL_RUNS_ROOT:?}
LOGS="$RUNS/logs"
exec >>"$LOGS/$SESSION.out" 2>>"$LOGS/$SESSION.err"
CPUS=${PAMWSL_CPUS:-8}
ENVS=${PAMWSL_ENVS_ROOT:?}
ENV_NAME=${PAMWSL_ENV_NAME:-pamwsl_cpu}
echo "pamwsl job=$ID node=$(hostname) restart=0 cpus=$CPUS gpus=${PAMWSL_TOASTER_GPUS:-none} session=$SESSION args=$*"

unset PYTHONPATH PYTHONHOME VIRTUAL_ENV LD_LIBRARY_PATH LD_PRELOAD CONDA_PREFIX
rc=0
bash "$CODE/toaster/env_build_toaster.sh" || rc=$?
if [[ $rc -ne 0 ]]; then
  echo "pamwsl job=$ID finished rc=$rc (env build failed)"; echo "$rc" > "$LOGS/$SESSION.rc"; exit "$rc"
fi
# shellcheck disable=SC1090
source "$ENVS/$ENV_NAME/bin/activate"

export PAMWSL_CODE_ROOT="$CODE"
export PAMWSL_PROFILE=${PAMWSL_PROFILE:-toaster}   # the GPU-server profile of configs/paths.yaml
export PYTHONPATH="$CODE"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2
# Float32 precision for Perch 2.0 (as in slurm/inside.sh): PAMWSL_PERCH_FP32=1 (set
# for every job that computes or reads back a Perch 2.0 number, CPU or GPU) = float32 everywhere: cuBLAS / cuDNN never
# use TensorFloat-32 (NVIDIA_TF32_OVERRIDE=0) and the JAX default matmul / conv precision is 'highest'. Without the
# flag nothing changes here (other job families, e.g. the torch CNN jobs, keep their behaviour); the Perch
# entry points (pamwsl/perch.py, ig_flax.py, anat_ft_perch.py, ft_rev.py) refuse to run without it.
case "${PAMWSL_PERCH_FP32:-}" in
  1) export NVIDIA_TF32_OVERRIDE=0 JAX_DEFAULT_MATMUL_PRECISION=highest ;;
  ""|0) ;;
  *) echo "inside: PAMWSL_PERCH_FP32 must be 0 or 1, got '${PAMWSL_PERCH_FP32}'" >&2; echo 2 > "$LOGS/$SESSION.rc"; exit 2 ;;
esac
export SLURM_JOB_ID="$ID" SLURM_JOB_NAME="$NAME" SLURM_CPUS_PER_TASK="$CPUS" SLURM_JOB_NODELIST="$(hostname)" SLURM_RESTART_COUNT=0
export PAMWSL_HOST_KIND=${PAMWSL_HOST_KIND:-gpu_server}
[[ -n "${PAMWSL_ARRAY_TASK:-}" ]] && export SLURM_ARRAY_TASK_ID="$PAMWSL_ARRAY_TASK"
if [[ "${PAMWSL_GPU:-0}" == 1 ]]; then
  export CUDA_VISIBLE_DEVICES="$PAMWSL_TOASTER_GPUS" CUDA_DEVICE_ORDER=PCI_BUS_ID
  # Same TF/XLA settings as slurm/inside.sh.
  export TF_FORCE_GPU_ALLOW_GROWTH=true TF_DETERMINISTIC_OPS=1
  if [[ "${PAMWSL_SHARE_GPU:-1}" != 0 ]]; then
    # Shared cards are the default: JAX never preallocates and is capped at a fraction of the card; TF grows on
    # demand (above); torch's caching allocator only takes what the job needs.
    # The 0.40 cap applies only when other users are on the card at launch; on a free card JAX grows on demand.
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    if [[ "${PAMWSL_GPU_SHARED:-0}" == 1 ]]; then export XLA_PYTHON_CLIENT_MEM_FRACTION=${PAMWSL_JAX_MEM_FRACTION:-0.40}; fi
    echo "inside: GPU ${PAMWSL_TOASTER_GPUS} shared_with_others=${PAMWSL_GPU_SHARED:-0} (at launch: ${PAMWSL_GPU_SHARED_AT_LAUNCH:-?}); TF allow-growth on, JAX preallocation off"
  fi
  XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_enable_triton_gemm=false"
  # The GPU server has no system CUDA toolkit (Slurm-cluster jobs get one from the NGC image): the env's NVIDIA
  # wheels provide the libraries, ptxas (CUDA >= 12.8 can target Blackwell sm_120) and libdevice.
  SP=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  for d in "$SP"/nvidia/*/lib; do [[ -d "$d" ]] && LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$d"; done
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
  # ptxas must be CUDA >= 12.8 to target sm_120. The env's own nvidia-cuda-nvcc wheel is used when it is
  # new enough (pamwsl_gpu pins 12.9.86); otherwise (e.g. anat_jax, 12.5) the standalone
  # nvidia-cuda-nvcc-cu12==12.9.86 in PAMWSL_CUDA_NVCC_DIR is used - on the Slurm cluster the NGC 25.06 image's
  # CUDA 12.9 toolkit plays this role. The env's packages are not changed.
  ptxas_ok() { local v; v=$("$1" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1 \2/p'); [[ -n "$v" ]] && (( ${v% *} > 12 || (${v% *} == 12 && ${v#* } >= 8) )); }
  NVCC_DIR=""
  if [[ -x "$SP/nvidia/cuda_nvcc/bin/ptxas" ]] && ptxas_ok "$SP/nvidia/cuda_nvcc/bin/ptxas"; then
    NVCC_DIR="$SP/nvidia/cuda_nvcc"
  else
    T=${PAMWSL_CUDA_NVCC_DIR:-$ENVS/_cuda_nvcc_12.9.86/nvidia/cuda_nvcc}
    if [[ -x "$T/bin/ptxas" ]] && ptxas_ok "$T/bin/ptxas"; then NVCC_DIR="$T"
    else echo "warning: no ptxas >= 12.8 found (XLA/JIT code for sm_120 may fail); set PAMWSL_CUDA_NVCC_DIR (pip install --target <dir> nvidia-cuda-nvcc-cu12==12.9.86)" >&2; fi
  fi
  if [[ -n "$NVCC_DIR" ]]; then
    export PATH="$NVCC_DIR/bin:$PATH"
    XLA_FLAGS="$XLA_FLAGS --xla_gpu_cuda_data_dir=$NVCC_DIR"
  fi
  export XLA_FLAGS
else
  export CUDA_VISIBLE_DEVICES=""
fi
export MPLBACKEND=Agg

cd "$CODE"
chash=$(python -c 'from pamwsl.provenance import code_hash; print(code_hash()[0])' 2>/dev/null || echo unavailable)
echo "inside: $(hostname) python=$(command -v python) $(python -V 2>&1) code=$CODE code_hash=$chash env=$ENV_NAME env_ready=$(cut -d' ' -f1 "$ENVS/$ENV_NAME.READY") profile=$PAMWSL_PROFILE CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
[[ "${PAMWSL_GPU:-0}" == 1 ]] && echo "inside: ptxas=$(command -v ptxas || echo none) XLA_FLAGS=$XLA_FLAGS"
# Runs root and precision environment are checked before every job (audit/roots.py check-env).
if ! python -m audit.roots check-env; then
  echo "pamwsl job=$ID finished rc=2 (refused by audit/roots.py check-env)"; echo 2 > "$LOGS/$SESSION.rc"; exit 2
fi

child=''
trapped=0
trap 'trapped=1; [[ -z "$child" ]] || kill -TERM "$child" 2>/dev/null || true' HUP TERM INT
set +e
python -u "$@" &
child=$!
wait "$child"; rc=$?
# As in slurm/run_cpu.sh: after a trapped signal, wait again until one wait completes untrapped.
while [[ $trapped -eq 1 ]]; do
  trapped=0
  wait "$child"; r=$?
  [[ $r -eq 127 ]] && break
  rc=$r
done
set -e
echo "pamwsl job=$ID finished rc=$rc"
echo "$rc" > "$LOGS/$SESSION.rc"
[[ $rc -eq 75 ]] && echo "driver asked for a requeue (exit 75); there is no requeue here: relaunch by hand with the same runs root" >&2
exit "$rc"
