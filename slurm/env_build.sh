#!/usr/bin/env bash
# Slurm cluster (container-based). On a GPU server without a scheduler use toaster/env_build_toaster.sh.
# Build the pamwsl CPU venv idempotently. Run INSIDE the container (python3.12 of
# nvcr.io_nvidia_pytorch_25.06); inside.sh calls it at every job start.
#
#   <envs>/<name>/               the venv
#   <envs>/<name>.READY          sha256 of the requirements file it was built from
#   <envs>/<name>.resolved.txt   pip freeze --all of the built env
#
# If READY exists but the requirements changed, the script refuses to touch the existing env
# (a running job may use it): set PAMWSL_ENV_NAME to a new name (e.g. pamwsl_cpu_v2) instead.
#
# One builder at a time ACROSS NODES: flock is not reliable across nodes on shared cluster file systems
# (e.g. BeeGFS or NFS without global locks), so the lock is the atomic `mkdir <envs>/<name>.building`.
# The builder refreshes <lock>/heartbeat every 30 s; other jobs wait for READY. A lock whose
# heartbeat is older than PAMWSL_ENV_LOCK_STALE_S (600 s) belongs to a killed builder: the
# waiting job stops with exit 4 and says which directory to remove (never removed automatically,
# because two waiters could otherwise delete each other's fresh lock).
set -euo pipefail
CODE=${PAMWSL_CODE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
ENVS=${PAMWSL_ENVS_ROOT:?set PAMWSL_ENVS_ROOT (folder of the Python environments)}
NAME=${PAMWSL_ENV_NAME:-pamwsl_cpu}
REQ=${PAMWSL_REQUIREMENTS:-$CODE/requirements/pamwsl_cpu.txt}
ENV="$ENVS/$NAME"
READY="$ENVS/$NAME.READY"
mkdir -p "$ENVS"
want=$(sha256sum "$REQ" | cut -d' ' -f1)

check_ready() {  # 0 = ready and matching, 1 = not built, exits 3 on a mismatch
  [[ -f "$READY" ]] || return 1
  local have
  have=$(cut -d' ' -f1 "$READY")
  if [[ "$have" == "$want" ]]; then
    echo "env_build: $NAME ready ($want)"
    return 0
  fi
  echo "env_build: $NAME was built from another requirements file ($have != $want)." >&2
  echo "env_build: set PAMWSL_ENV_NAME to a new name to build a second env." >&2
  exit 3
}

check_ready && exit 0

LOCK="$ENVS/$NAME.building"
STALE_S=${PAMWSL_ENV_LOCK_STALE_S:-600}
MAX_WAIT_S=${PAMWSL_ENV_LOCK_MAX_WAIT_S:-5400}
waited=0
while ! mkdir "$LOCK" 2>/dev/null; do
  check_ready && exit 0      # another job finished the build while we waited
  now=$(date +%s)
  hb=$(stat -c %Y "$LOCK/heartbeat" 2>/dev/null || stat -c %Y "$LOCK" 2>/dev/null || echo "$now")
  age=$(( now - hb ))
  owner=$(cat "$LOCK/owner" 2>/dev/null || echo '?')
  if (( age > STALE_S )); then
    echo "env_build: lock $LOCK looks abandoned (heartbeat ${age}s old, owner: $owner)." >&2
    echo "env_build: if that job is gone, remove the lock and the half-built env: rm -rf '$LOCK' '$ENV'" >&2
    exit 4
  fi
  if (( waited >= MAX_WAIT_S )); then
    echo "env_build: gave up after ${waited}s waiting for $LOCK (owner: $owner)" >&2
    exit 4
  fi
  echo "env_build: another job is building $NAME (owner: $owner); waiting"
  sleep 20; waited=$((waited + 20))
done

hb_pid=''
release_lock() {
  [[ -n "$hb_pid" ]] && kill "$hb_pid" 2>/dev/null || true
  rm -rf "$LOCK"
}
trap release_lock EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
echo "job=${SLURM_JOB_ID:-none} host=$(hostname) pid=$$ since=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOCK/owner"
touch "$LOCK/heartbeat"
( while sleep 30; do touch "$LOCK/heartbeat" 2>/dev/null || exit 0; done ) &
hb_pid=$!
check_ready && exit 0        # the previous lock holder finished just before we got the lock

echo "env_build: building $ENV from $REQ"
unset PIP_CONSTRAINT PYTHONPATH PYTHONHOME LD_LIBRARY_PATH LD_PRELOAD  # see inside.sh
rm -rf "$ENV"               # only reached by the lock holder when no READY marker exists (half-built env)
python3 -m venv "$ENV"
"$ENV/bin/python" -m pip install --no-cache-dir --upgrade "pip==25.0.1"
"$ENV/bin/python" -m pip install --no-cache-dir -r "$REQ"
"$ENV/bin/python" -m pip check
"$ENV/bin/python" - <<'PY'
import importlib.util
import numpy, pandas, scipy, sklearn, soundfile, torch, torchaudio, yaml
print("numpy", numpy.__version__, "torch", torch.__version__, "torchaudio", torchaudio.__version__,
      "libsndfile", soundfile.__libsndfile_version__)
if importlib.util.find_spec("tensorflow"):   # torch-only envs (e.g. requirements/x2_torch.txt) have no TF
    import tensorflow as tf
    print("tf", tf.__version__)
    assert hasattr(tf.lite, "Interpreter"), "tf.lite.Interpreter missing"
PY
"$ENV/bin/python" -m pip freeze --all > "$ENVS/$NAME.resolved.txt"
echo "$want  $(basename "$REQ")" > "$READY"
echo "env_build: $NAME READY"
